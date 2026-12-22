use crate::model::Image;
pub struct Planes {
    pub codes: Vec<u32>,
    pub scales: Vec<f32>,
}
impl Planes {
    pub fn new(a: &Image) -> Self {
        let mut codes = Vec::with_capacity(a.digits.len() / 4);
        let mut scales = Vec::with_capacity(a.scales.len());
        for l in 0..6 {
            for (first, rows, n) in [
                (0, 864, 9),
                (7776, 288, 9),
                (10368, 768, 9),
                (17280, 768, 9),
                (24192, 288, 24),
            ] {
                let base = l * 31104 + first;
                assert_eq!(base, scales.len());
                for b in 0..n {
                    for r in 0..rows {
                        scales.push(a.scales[base + r * n + b]);
                    }
                    for g in 0..4 {
                        for r in 0..rows {
                            let i = 16 * (base + r * n + b) + g * 4;
                            codes.push(u32::from_le_bytes(a.digits[i..i + 4].try_into().unwrap()));
                        }
                    }
                }
                // Inverse walk in original row-major order.
                for r in 0..rows {
                    for b in 0..n {
                        let i = base + r * n + b;
                        let t = base + b * rows;
                        assert_eq!(a.scales[i].to_bits(), scales[t + r].to_bits());
                        for g in 0..4 {
                            let j = i * 16 + 4 * g;
                            assert_eq!(
                                a.digits[j..j + 4],
                                codes[4 * t + g * rows + r].to_le_bytes()
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            (codes.len() * 4, scales.len()),
            (a.digits.len(), a.scales.len())
        );
        Self { codes, scales }
    }
}
