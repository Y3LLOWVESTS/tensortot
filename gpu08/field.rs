// Pure integer geometry and schedule. The two strands index opposing halves
// of the 288-coordinate residual. Projection arithmetic lives in the adapter.
use crate::vision::{H, U};
pub const N: usize = 288;
pub const K: usize = 12;
pub struct Path08 {
    pub j: [u32; K + 1],
    pub turn: [u32; K + 1],
    pub shift: [u32; K + 1],
}
impl Path08 {
    pub fn build(step: u32, limit: u32) -> Option<Self> {
        let (mut a, mut c) = (H, 0u32);
        let mut tick = 0u32;
        while tick < limit && tick < 128 {
            tick = tick.checked_add(1)?;
            a = a.wrapping_add(5 * U);
            c = c.wrapping_sub(7 * U);
            if a == 0 && c == H {
                break;
            }
        }
        if (a, c, tick) != (0, H, 128) {
            return None;
        }
        a = H;
        c = 0;
        let mut path = Self {
            j: [0; K + 1],
            turn: [0; K + 1],
            shift: [0; K + 1],
        };
        let mut m = 0;
        for j in 0..=128u32 {
            if j != 0 {
                tick = tick.checked_add(1)?;
                if tick > limit {
                    return None;
                }
                a = a.wrapping_add(step);
                c = c.wrapping_add(step);
            }
            assert_eq!(a.wrapping_add(H), c);
            if j == (128 * m as u32).div_ceil(K as u32) {
                path.j[m] = j;
                path.turn[m] = a;
                let slot = |angle| ((u64::from(angle) * N as u64) >> 32) as u32;
                path.shift[m] = slot(a);
                assert_eq!(slot(c), (slot(a) + 144) % 288);
                m += 1;
            }
        }
        if m != K + 1 || (a != 0 && a != H) {
            return None;
        }
        Some(path)
    }
    pub fn fixed() -> Self {
        let p = Self::build(3 * U, 256).unwrap();
        assert!(Self::build(3 * U + 1, 256).is_none() && Self::build(3 * U, 255).is_none());
        for k in 0..=K {
            assert_eq!(p.turn[k], crate::vision::angle(p.j[k]));
            let mut used = [false; N];
            for i in 0..N {
                let v = p.slot(k, i);
                assert!(!used[v]);
                used[v] = true;
            }
            if k != 0 {
                let d = p.j[k] - p.j[k - 1];
                assert_eq!((blend(0, d), blend(d, d)), (0, 1 << 24));
                assert!((0..d).all(|u| blend(u, d) < blend(u + 1, d)));
            }
        }
        assert_eq!(p.shift[K], 0);
        p
    }
    #[inline]
    pub fn slot(&self, k: usize, i: usize) -> usize {
        (i + self.shift[k] as usize) % N
    }
}
// Cubic smoothstep on a climb interval. Only endpoints feed a model update.
fn blend(u: u32, d: u32) -> u32 {
    assert!(u <= d && d != 0);
    let (u, d) = (u as u64, d as u64);
    ((u * u * (3 * d - 2 * u) * (1 << 24)) / (d * d * d)) as u32
}

// The adapter supplies exact dyadic coordinates and one held field per interval.
// Move each coordinate through every tick, accumulating Q24-weighted increments.
// Data stay in ring order. The result has the same scale as the input.
impl Path08 {
    pub fn integrate(&self, k: usize, x: [i128; N], delta: [i128; N]) -> [i128; N] {
        const ONE: i128 = 1 << 24;
        let d = self.j[k + 1] - self.j[k];
        let mut ring = x.map(|v| v * ONE);
        let mut old = self.shift[k] as usize;
        for u in 1..=d {
            let increment = i128::from(blend(u, d) - blend(u - 1, d));
            let theta = crate::vision::angle(self.j[k] + u);
            let new = ((u64::from(theta) * N as u64) >> 32) as usize;
            let prev = ring;
            for i in 0..N / 2 {
                for j in [i, i + N / 2] {
                    ring[(j + new) % N] = prev[(j + old) % N] + increment * delta[j];
                }
            }
            old = new;
        }
        assert_eq!(old, self.shift[k + 1] as usize);
        ring.map(|v| {
            assert_eq!(v % ONE, 0);
            v / ONE
        })
    }
}
