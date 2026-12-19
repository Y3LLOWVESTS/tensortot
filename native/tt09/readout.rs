impl Head {
    pub fn field_rows(&self) -> Vec<Vec<f64>> {
        (0..U).map(|j| weight(self, j).to_vec()).collect()
    }
    pub fn query(x: &State) -> Vec<f64> {
        let mut v = vec![];
        for chunk in x.chunks_exact(32) {
            let b = Input::make(chunk);
            v.extend(b.q.map(|q| q as f64 * b.d as f64));
        }
        v
    }
}
