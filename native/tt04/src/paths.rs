// Deterministic field compiler. All samples, slopes and moment checks are integers.
use crate::vision::{angle, tri, wave, H, U};
pub const D: usize = 288;
pub const R: usize = 24;
pub type Path = [i32; D];
pub fn bank(mode: &str, side: usize) -> Vec<Path> {
    let mut cols: Vec<_> = (0..D).collect();
    if mode == "shuffle" {
        let mut s = 0x8742u32;
        for i in (1..D).rev() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            cols.swap(i, s as usize % (i + 1));
        }
    }
    let mut rows = Vec::new();
    for tile in 0..3 {
        let n = usize::min(128, D - tile * 128);
        for slot in 0..8 {
            let mut row = [0; D];
            let k = (slot % 4 * 2 + side) as u32;
            let bias = if slot < 4 { 0 } else { H / 2 };
            for j in 1..=n as u32 {
                let off = U.wrapping_mul(128 + j).wrapping_add(bias);
                let v = wave(angle(j), k, j, off);
                let opposite = wave(angle(j).wrapping_add(H), k, j, off);
                assert_eq!(opposite, if side == 0 { v } else { -v });
                // A flat ramp with identical increment and offset is an exact control.
                let flat = H
                    .wrapping_mul(k)
                    .wrapping_add(U.wrapping_mul(128))
                    .wrapping_add(bias)
                    .wrapping_add(U.wrapping_mul((3 * k + 3) * j));
                assert_eq!(v, tri(flat));
                let z = if mode == "walsh" {
                    if ((j - 1) & (2 * slot + side + 1) as u32).count_ones() % 2 == 0 {
                        32767
                    } else {
                        -32767
                    }
                } else {
                    v as i32
                };
                row[cols[tile * 128 + j as usize - 1]] = z;
            }
            rows.push(row);
        }
    }
    rows
}
pub fn proof(x: &[i32; D]) -> usize {
    let mut ramps = [0i64; D];
    let (mut total, mut ramp) = (0i64, 0i64);
    for i in (0..D).rev() {
        ramps[i] = ramp;
        total += i64::from(x[i]);
        ramp += total;
    }
    let mut terms = 0;
    for side in 0..2 {
        for b in bank("orbit", side) {
            let mut y = 0i64;
            for i in 0..D {
                let (c, moment) = match i {
                    0 => (b[0], total),
                    1 => (b[1] - b[0], ramps[0]),
                    _ => (b[i] - 2 * b[i - 1] + b[i - 2], ramps[i - 1]),
                };
                if c != 0 {
                    terms += 1;
                    y += i64::from(c) * moment
                }
            }
            let direct: i64 = x
                .iter()
                .zip(b)
                .map(|(&a, b)| i64::from(a) * i64::from(b))
                .sum();
            assert_eq!(direct, y);
        }
    }
    terms
}
