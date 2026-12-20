use crate::vision::{tri, H, U};
pub fn pair(i: usize, t: usize) -> (i32, i32) {
    let phase = U.wrapping_mul(
        (t as u32)
            .wrapping_mul(3 + 2 * (i % 4) as u32)
            .wrapping_add(11 * i as u32),
    );
    let a = tri(phase) as i32;
    let b = tri(phase.wrapping_add(H)) as i32;
    debug_assert_eq!(a, -b);
    (a, b)
}
pub fn check() {
    for i in 0..24 {
        for t in 0..128 {
            let (a, b) = pair(i, t);
            assert_eq!(a, -b);
            assert_eq!(pair(i, t + 256), (a, b));
        }
    }
}
