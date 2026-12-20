// Paired-wave residual gradient fitting. Floating point is confined to offline
// teacher regression; runtime is a quantized integer dot product.
pub const N: usize = 8;
pub type Vector = [i16; N];
pub struct Example {
    pub key: u64,
    pub x: Vector,
    pub top: Vec<(u16, u64)>,
}
pub struct Readout {
    weights: Vec<Vector>,
}
impl Readout {
    pub fn fit(data: &[Example], prior: impl Fn(u64, u16) -> i32) -> Self {
        let mut w = vec![[0f32; N]; 32000];
        for epoch in 0..4 {
            let eta = 0.015 / (1. + epoch as f32 * 0.5);
            for e in data {
                let gold = e.top[0].0 as usize;
                let x = e.x.map(|a| a as f32 / 128.);
                let base = (prior(e.key, gold as u16).max(4) as f32).ln();
                for &(token, gap) in e.top.iter().skip(1).take(8) {
                    let id = token as usize;
                    let estimated = (0..N).map(|j| (w[gold][j] - w[id][j]) * x[j]).sum::<f32>()
                        + base
                        - (prior(e.key, token).max(4) as f32).ln();
                    let target = (gap as f32 / 256.).min(6.);
                    let delta = (target - estimated).clamp(-2., 2.) * eta;
                    for j in 0..N {
                        w[gold][j] = (w[gold][j] * 0.99999 + delta * x[j]).clamp(-4., 4.);
                        w[id][j] = (w[id][j] * 0.99999 - delta * x[j]).clamp(-4., 4.);
                    }
                }
            }
        }
        let weights = w
            .into_iter()
            .map(|r| r.map(|a| (a * 256.).round() as i16))
            .collect();
        Self { weights }
    }
    #[inline]
    pub fn correct(&self, id: usize, x: &Vector, s: i32, gain: i32) -> i32 {
        let q = (0..N)
            .map(|j| x[j] as i32 * self.weights[id][j] as i32)
            .sum::<i32>()
            / 128;
        let factor = (256 + q * gain / 4).clamp(32, 1024);
        (s as i64 * factor as i64 / 256).max(1) as i32
    }
}
