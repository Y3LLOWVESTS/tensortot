// One char4 at the same coordinate across adjacent rows is contiguous.
impl Head {
    pub fn planes02(&self) -> (Vec<u32>, Vec<f32>, Vec<u32>) {
        let mut data = vec![0; U * 72];
        let mut factors = vec![0.; U * 9];
        let mut first = vec![u32::MAX; U];
        for (i, &r) in self.map.iter().enumerate() {
            first[r as usize] = first[r as usize].min(i as u32);
        }
        assert!(first.windows(2).all(|w| w[0] < w[1]) && first[U - 1] < VOC as u32);
        for r in 0..U {
            for j in 0..9 {
                let idx = r * 9 + j;
                factors[j * U + r] = self.unique_scales[idx];
                for k in 0..8 {
                    let a = idx * 34 + 2 + 4 * k;
                    data[(j * 8 + k) * U + r] =
                        u32::from_le_bytes(self.packed[a..a + 4].try_into().unwrap());
                }
            }
        }
        (data, factors, first)
    }
}
impl Envelope {
    pub fn meta03(&self, h: &Head) -> Vec<f32> {
        let anchor: Vector = self.anchor.map(|a| a as f32 as f64);
        let anchor = &anchor;
        let square = product(anchor, anchor);
        let mut meta = vec![0.; D + 2 * U + 256];
        for (i, &a) in anchor.iter().enumerate() {
            meta[i] = a as f32;
        }
        for r in 0..U {
            let w = weight(h, r);
            assert!(product(&w, &w) < 1.);
            let c = (product(anchor, &w) / square * 32768.).round() / 32768.;
            let residual: Vector = std::array::from_fn(|i| w[i] - c * anchor[i]);
            meta[D + r] = c as f32;
            meta[D + U + r] = (product(&residual, &residual).sqrt() + 1e-7) as f32;
        }
        for i in 0..256 {
            meta[D + 2 * U + i] = f32::from_bits(self.order[i] as u32);
        }
        meta
    }
}
