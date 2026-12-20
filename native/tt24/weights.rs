impl Fused<'_> {
    // Model adapter: fixed signed projections of the actual Q4 embedding rows.
    // The compiled integer coefficients are used by the online field.
    pub fn field_drives(&self) -> Vec<[i32; 2]> {
        (0..32000)
            .map(|id| {
                let mut x = [0.; D];
                expand(&self.0.embedding[id * 162..][..162], &mut x);
                let mut a = [0.; 2];
                let scale = x.iter().map(|z| z * z).sum::<f32>().sqrt().max(0.000001);
                for (i, &z) in x.iter().enumerate() {
                    a[0] += if (i * 73 + 11) % 127 < 63 { z } else { -z };
                    a[1] += if (i * 43 + 23) % 131 < 65 { z } else { -z };
                }
                a.map(|s| (s / scale * 64.).round().clamp(-128., 127.) as i32)
            })
            .collect()
    }
}
