pub struct Short {
    bytes: Vec<u8>,
    scales: Vec<f32>,
    ids: Vec<usize>,
    pub logits: Vec<f32>,
}
impl Short {
    pub fn new(h: &Head, pack: &Packed, hot: &[usize]) -> Self {
        let mut bytes = vec![];
        let mut scales = vec![];
        let mut ids = vec![];
        for &i in hot {
            bytes.extend_from_slice(&h.packed[i * STRIDE..][..STRIDE]);
            scales.extend_from_slice(&h.unique_scales[i * 9..][..9]);
            ids.push(pack.first[i]);
        }
        assert!(ids.windows(2).all(|z| z[0] < z[1]));
        Self {
            bytes,
            scales,
            ids,
            logits: vec![0.; hot.len()],
        }
    }
    pub fn pick(&mut self, x: &State) -> usize {
        let q = std::array::from_fn(|i| Input::make(&x[i * 32..][..32]));
        fast_project(&self.bytes, &self.scales, &q, &mut self.logits);
        self.ids[crate::best(&self.logits)]
    }
}
impl Short {
    pub fn tokens(&self) -> &[usize] {
        &self.ids
    }
}
impl Packed {
    pub fn close(&self) -> bool {
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &v in &self.scores {
            b = b.max(a.min(v));
            a = a.max(v);
        }
        a - b < 0.125
    }
}
