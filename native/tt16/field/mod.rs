// Q32 turns, half-turn lockstep. Only this fixed-point observer defines lag weights.
use crate::vision::{angle, wave, H, U};
pub const LAGS: usize = 16;
pub const LANES: usize = 8;
#[derive(Clone, Copy)]
pub enum Map {
    Orbit,
    Shift,
    Flat,
}
pub fn weights(map: Map, lag: usize) -> [i16; LANES] {
    assert!(lag < LAGS);
    let mut r = [0; LANES];
    if lag < 2 {
        r[lag] = 256;
        return r;
    }
    let i = lag - 2;
    if matches!(map, Map::Flat) {
        r[2 + i * 6 / (LAGS - 2)] = 128;
        return r;
    }
    let z = if matches!(map, Map::Shift) {
        (i + 7) % 14
    } else {
        i
    };
    let j = 1 + ((z * 127) / 13) as u32;
    let a = angle(j);
    let c = a.wrapping_add(H);
    for pair in 0..3 {
        let k = [2u32, 4, 8][pair];
        let off = U.wrapping_mul(128 + j + pair as u32 * 17);
        let even = wave(a, k, j, off);
        let odd = wave(a, k + 1, j, off);
        assert_eq!(even, wave(c, k, j, off));
        assert_eq!(-odd, wave(c, k + 1, j, off));
        let left = even + odd;
        let right = even - odd;
        assert_eq!((left + right, left - right), (2 * even, 2 * odd));
        r[2 + pair * 2] = (left / 512) as i16;
        r[3 + pair * 2] = (right / 512) as i16;
    }
    r
}
pub fn verify() {
    for i in 2..LAGS {
        assert_eq!(
            weights(Map::Orbit, i),
            weights(Map::Shift, 2 + (i - 2 + 7) % 14)
        );
    }
}
