impl Head {
    pub fn weights32(&self) -> (Vec<State>, Vec<usize>) {
        let rows = (0..U)
            .map(|r| {
                std::array::from_fn(|j| {
                    let g = j / 32;
                    self.packed[r * 306 + g * 34 + 2 + j % 32] as i8 as f32
                        * self.unique_scales[r * 9 + g]
                })
            })
            .collect();
        (rows, self.map.iter().map(|&r| r as usize).collect())
    }
    pub fn effective32(x: &State) -> State {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        std::array::from_fn(|i| q[i / 32].q[i % 32] as f32 * q[i / 32].d)
    }
}
