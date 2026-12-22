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
