// One independent fixed-v1 fixture. The arithmetic observer never samples RGB.
pub const H: u32 = 1 << 31;
pub const U: u32 = 1 << 24;
pub fn tri(phase: u32) -> i128 {
    let q = i128::from(phase >> 16);
    2 * q.min(65535 - q) - 32767
}
pub fn wave(angle: u32, k: u32, j: u32, offset: u32) -> i128 {
    let height = ((u64::from(j) << 32) / 128) as u32;
    tri(angle
        .wrapping_mul(k)
        .wrapping_add(height)
        .wrapping_add(offset))
}
pub fn angle(j: u32) -> u32 {
    H.wrapping_add((3 * U).wrapping_mul(j))
}
fn independent(j: i128, k: i128, side: i128) -> i128 {
    let q = (k * (32768 + 768 * j + side) + 512 * j + 256 * (128 + j)) % 65536;
    if q < 32768 {
        2 * q - 32767
    } else {
        98303 - 2 * q
    }
}
fn rgb_rim(phase: u32, t: u32) -> [u8; 3] {
    let hue = phase
        .wrapping_add(H / 2)
        .wrapping_add((t % 4096).wrapping_mul(5 << 20));
    let h = u64::from(hue) * 6;
    let f = (((h & 0xffff_ffff) * 255) >> 32) as u8;
    [
        [255, f, 0],
        [255 - f, 255, 0],
        [0, 255, f],
        [0, 255 - f, 255],
        [f, 0, 255],
        [255, 0, 255 - f],
    ][(h >> 32) as usize]
}
#[derive(Debug, PartialEq, Eq)]
struct Commit {
    tick: u32,
    pair: [i128; 2],
    rgb: [[u8; 3]; 2],
}
fn attempt(limit: u32, step: u32) -> Option<Commit> {
    let (mut a, mut c) = (H, 0u32);
    let mut climb = None;
    let (mut even, mut odd) = (0i128, 0i128);
    let mut dense = [0i128; 2];
    for t in 1..=limit {
        let Some(prev) = climb else {
            a = a.wrapping_add(5 * U);
            c = c.wrapping_sub(7 * U);
            if t == 32 || t == 96 {
                assert_eq!(a, c);
                assert_ne!(a, 0)
            }
            if (a, c) == (0, H) {
                assert_eq!(t, 128);
                (a, c) = (H, 0);
                climb = Some(0u32);
            }
            continue;
        };
        let j = prev + 1;
        climb = Some(j);
        a = a.wrapping_add(step);
        c = a.wrapping_add(H);
        let x = i128::from(j % 5) - 2;
        let e = wave(a, 2, j, U.wrapping_mul(t));
        let o = wave(a, 1, j, U.wrapping_mul(t));
        let (de, do_) = (x * (3 * e), x * (-2 * o));
        assert_eq!((de, do_), ((x * 3) * e, (-2 * x) * o));
        even += de;
        odd += do_;
        if step == 3 * U {
            assert_eq!(a, angle(j));
            for (i, s) in [0, 32768].into_iter().enumerate() {
                let y = x * (3 * independent(j.into(), 2, s) - 2 * independent(j.into(), 1, s));
                assert_eq!(y, if i == 0 { de + do_ } else { de - do_ });
                dense[i] += y;
            }
        }
        if j == 128 {
            if a != 0 && a != H {
                return None;
            }
            let pair = [even + odd, even - odd];
            if step == 3 * U {
                assert_eq!(pair, dense);
                assert_eq!((even, odd), (-9228, -4096))
            }
            return Some(Commit {
                tick: t,
                pair,
                rgb: [rgb_rim(a, t), rgb_rim(c, t)],
            });
        }
    }
    None
}
pub fn verify() {
    for p in 0..65536u32 {
        let w = p << 16;
        assert_eq!(tri(w.wrapping_add(H)), -tri(w))
    }
    assert_eq!(attempt(255, 3 * U), None);
    assert_eq!(attempt(256, 3 * U + 1), None);
    let good = attempt(256, 3 * U).unwrap();
    assert_eq!(
        good,
        Commit {
            tick: 256,
            pair: [-13324, -5132],
            rgb: [[0, 160, 255], [255, 95, 0]]
        }
    );
    assert_eq!(attempt(256, 3 * U), Some(good));
    println!("fixed_v1 tick=256 pair=-13324,-5132 rgb=00A0FFFF5F00 miss=discard limit=discard");
}
