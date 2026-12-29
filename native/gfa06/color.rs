// A reversible palette on the Q4_K code alphabet. Keep the original scale
// and minimum beside it. Equal colors need not have equal real weights.
pub fn rgb(q: u8) -> [u8;3] {
    assert!(q < 16);
    [17*q, 34*q.min(15-q), 17*(15-q)]
}
pub fn inverse(c: [u8;3]) -> u8 {
    let q = c[0]/17;
    assert_eq!(rgb(q),c);
    q
}
pub type Grid = [u8;256];
pub const NAMES: [&str;4] = ["row", "plane", "frustum", "shuffled"];
const SHUFFLE: [usize;32] = [
    4,21,11,3,28,17,31,2,15,19,6,20,12,30,24,0,
    7,29,14,1,9,27,22,16,25,8,23,13,5,18,10,26,
];

// 32 angular bins, 16 opposite pairs. A row is a sample during lockstep.
// The field is a signed triangular wave rotating three bins per tick.
fn wave(turn: u16) -> i32 {
    let u = i32::from(turn >> 11);
    let t = u % 16;
    let v = (t.min(16-t) + 2)/4;
    if u < 16 { v } else { -v }
}
fn phase(r: usize, k: usize) -> u16 {
    ((k as u16) << 11).wrapping_add((r as u16).wrapping_mul(3 << 11))
}
pub fn coord(kind: usize, r: usize, k: usize) -> i32 {
    match kind {
        0 => 0,
        1 => k as i32,
        2 => wave(phase(r,k)),
        3 => wave(phase(r,SHUFFLE[k])),
        _ => unreachable!()
    }
}
pub fn pairs(kind: usize) -> [(usize,usize);16] {
    let mut inverse = [0usize;32];
    if kind == 3 {
        for (k,&u) in SHUFFLE.iter().enumerate() { inverse[u] = k; }
        for k in 0..32 { assert_eq!(SHUFFLE[inverse[k]], k); }
    } else {
        inverse = std::array::from_fn(|k| k);
    }
    std::array::from_fn(|k| (inverse[k], inverse[k+16]))
}
pub fn invariants() {
    for r in 0..8 {
        for k in 0..16 {
            assert_eq!(phase(r,k).wrapping_add(32768),phase(r,k+16));
            assert_eq!(coord(2,r,k),-coord(2,r,k+16));
        }
    }
    for q in 0..16 { assert_eq!(q,inverse(rgb(q))); }
}

#[derive(Clone, Copy, Default)]
pub struct Fit {
    pub kind: usize,
    pub c: [i32;8],
    pub g: i32,
    pub b: i32,
    pub misses: usize,
}
impl Fit {
    pub fn at(&self,r: usize,k: usize) -> i32 {
        self.c[r] + self.g * coord(self.kind,r,k)
    }
}
// Count centers in 0..15 that cover each value with a signed residual in -3..3.
fn hits(v: impl Iterator<Item=i32>) -> (i32,usize) {
    let mut edges = [0i32;17];
    for z in v {
        let lo = (z-3).max(0);
        let hi = (z+3).min(15);
        if lo <= hi {
            edges[lo as usize] += 1;
            edges[(hi+1) as usize] -= 1;
        }
    }
    let (mut count,mut best,mut center) = (0,0,0);
    for (i,&d) in edges[..16].iter().enumerate() {
        count += d;
        if count > best { best=count; center=i as i32; }
    }
    (center,best as usize)
}
pub fn fit(kind: usize,q: &Grid) -> Fit {
    let mut best = Fit { misses: 257, ..Fit::default() };
    for g in [0,-1,1] {
        if kind == 0 && g != 0 { continue; }
        for b in [0,-1,1] {
            if kind != 1 && b != 0 { continue; }
            let mut f = Fit {kind, c:[0;8], g, b, misses:256};
            if kind == 1 {
                let (a,n) = hits((0..256).map(|i| i32::from(q[i])-b*(i/32) as i32-g*(i%32) as i32));
                f.c = std::array::from_fn(|r| a+b*r as i32);
                f.misses -= n;
            } else {
                for r in 0..8 {
                    let (a,n) = hits((0..32).map(|k| i32::from(q[32*r+k])-g*coord(kind,r,k)));
                    f.c[r] = a;
                    f.misses -= n;
                }
            }
            if f.misses < best.misses { best=f; }
        }
    }
    best
}
