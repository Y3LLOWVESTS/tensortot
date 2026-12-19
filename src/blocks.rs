// Q4_0 and Q8_0. Units for numerical sums are 2^-24 times an integer input unit.
pub fn half_units(b: &[u8]) -> i128 {
    let bits = u16::from_le_bytes([b[0], b[1]]);
    let exp = (bits >> 10) & 31;
    let f = i128::from(bits & 1023);
    assert_ne!(exp, 31, "nonfinite fp16 scale");
    let mag = if exp == 0 { f } else { (1024 + f) << (exp - 1) };
    if bits >> 15 == 1 {
        -mag
    } else {
        mag
    }
}
pub fn codes(b: &[u8]) -> [i32; 32] {
    assert_eq!(b.len(), 18);
    std::array::from_fn(|j| i32::from((b[2 + (j % 16)] >> (4 * (j / 16))) & 15) - 8)
}
fn input(j: usize) -> i32 {
    ((29 * j + 13 * j / 7 + 71) % 255) as i32 - 127
}
pub fn dot8(row: &[u8]) -> i128 {
    row.chunks_exact(34)
        .enumerate()
        .map(|(i, b)| {
            let d: i32 = b[2..]
                .iter()
                .enumerate()
                .map(|(j, &v)| i32::from(v as i8) * input(i * 32 + j))
                .sum();
            half_units(b) * i128::from(d)
        })
        .sum()
}
pub struct Bank {
    sums: [i32; 8],
    half: [[i32; 8]; 8],
    x: [i32; 32],
}
impl Bank {
    pub fn new(i: usize) -> Self {
        let x: [i32; 32] = std::array::from_fn(|j| input(i * 32 + j));
        let sums = std::array::from_fn(|g| x[4 * g..4 * g + 4].iter().sum());
        let half = std::array::from_fn(|g| {
            std::array::from_fn(|m| {
                (0..4)
                    .map(|j| {
                        if m & (1 << j) != 0 {
                            x[4 * g + j]
                        } else {
                            -x[4 * g + j]
                        }
                    })
                    .sum()
            })
        });
        Self { sums, half, x }
    }
    // Prepacking is deliberately performed here for verification, not timed.
    pub fn check(&self, b: &[u8], q: &[i32; 32]) -> i128 {
        let dense: i32 = q.iter().zip(&self.x).map(|(v, x)| v * x).sum();
        let mut twice = 0i32;
        for g in 0..8 {
            twice -= self.sums[g];
            for k in 0..4 {
                let mut mask = 0usize;
                for j in 0..4 {
                    let col = g * 4 + j;
                    let nibble = if col < 16 {
                        b[2 + col] & 15
                    } else {
                        b[2 + col - 16] >> 4
                    };
                    mask |= usize::from((nibble >> k) & 1) << j;
                }
                let z = if mask < 8 {
                    self.half[g][mask]
                } else {
                    -self.half[g][15 - mask]
                };
                twice += z << k;
            }
        }
        assert_eq!(twice, 2 * dense, "antipodal lookup mismatch");
        half_units(b) * i128::from(twice / 2)
    }
}
