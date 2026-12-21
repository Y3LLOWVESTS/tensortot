impl Head {
    pub fn score31(&self, x: &State, id: usize) -> f32 {
        let r = self.row(id);
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        let mut y = [0.];
        fast_project(
            &self.packed[r * 306..][..306],
            &self.unique_scales[r * 9..][..9],
            &q,
            &mut y,
        );
        y[0]
    }
}
