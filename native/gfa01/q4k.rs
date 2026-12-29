use crate::{format::Tile, plane::*};
pub fn grid(tile: &Tile, j: usize) -> Grid {
    std::array::from_fn(|i| {
        let b = tile[i / 32][16 + j / 2 * 32 + i % 32];
        (if j % 2 == 0 { b & 15 } else { b >> 4 }) as i64
    })
}
fn factors(row: &[u8; 144], j: usize) -> (i64, i64) {
    let h = &row[4..16];
    let (s, z) = if j < 4 {
        (h[j] & 63, h[j + 4] & 63)
    } else {
        (
            (h[j + 4] & 15) | ((h[j - 4] >> 6) << 4),
            (h[j + 4] >> 4) | ((h[j] >> 6) << 4),
        )
    };
    (s as i64, z as i64)
}
// Finite binary16 times 2^24, evaluated exactly.
fn scaled(bytes: &[u8]) -> i64 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let exp = (bits >> 10) & 31;
    assert!(exp < 31, "nonfinite header");
    let m = i64::from(bits & 1023);
    let val = if exp == 0 { m } else { (1024 + m) << (exp - 1) };
    if bits >> 15 == 0 {
        val
    } else {
        -val
    }
}
pub fn effective(tile: &Tile, j: usize, q: &Grid) -> Grid {
    std::array::from_fn(|i| {
        let row = &tile[i / 32];
        let (s, z) = factors(row, j);
        scaled(row) * s * q[i] - scaled(&row[2..]) * z
    })
}
pub type UV = [[i64; 2]; 8];
pub fn accumulate(uv: &mut UV, tile: &Tile, j: usize, x: &Input, t: [i64; 8]) {
    let a: i64 = x.iter().sum();
    for r in 0..8 {
        let (s, z) = factors(&tile[r], j);
        uv[r][0] += s * t[r];
        uv[r][1] += z * a;
    }
}
// Independent scalar walk over the packed pairs. Extract high group scale
// bits by division and accumulate both terms one element at a time.
pub fn reference(tile: &Tile, x: &[Input; 8]) -> UV {
    let mut uv = [[0; 2]; 8];
    for (r, row) in tile.iter().enumerate() {
        for (p, packed) in row[16..].chunks_exact(32).enumerate() {
            for (k, &byte) in packed.iter().enumerate() {
                for (side, code) in [byte % 16, byte / 16].into_iter().enumerate() {
                    let j = 2 * p + side;
                    let id = j % 4;
                    let low = row[4 + id];
                    let high = row[8 + id];
                    let ext = row[12 + id];
                    let (s, z) = if j < 4 {
                        (low % 64, high % 64)
                    } else {
                        (ext % 16 + 16 * (low / 64), ext / 16 + 16 * (high / 64))
                    };
                    uv[r][0] += i64::from(s) * i64::from(code) * x[j][k];
                    uv[r][1] += i64::from(z) * x[j][k];
                }
            }
        }
    }
    uv
}
pub fn fixture() -> [[Input; 8]; 26] {
    let mut state = 0x724588121903531au64;
    std::array::from_fn(|_| {
        std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 255) as i64 - 127
            })
        })
    })
}
pub fn check() {
    assert_eq!(
        (scaled(&[0, 60]), scaled(&[1, 0]), scaled(&[0, 188])),
        (1 << 24, 1, -(1 << 24))
    );
    let mut block = [0u8; 144];
    block[4] = 0x82;
    block[8] = 0xc3;
    block[12] = 0x54;
    block[16] = 0x91;
    assert_eq!(factors(&block, 0), (2, 3));
    assert_eq!(factors(&block, 4), (36, 53));
    assert_eq!((grid(&[block; 8], 0)[0], grid(&[block; 8], 1)[0]), (1, 9));
}
