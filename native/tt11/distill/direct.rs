impl Direct {
    pub fn weights(&self) -> &[[f32; 256]] {
        &self.matrix
    }
    pub fn tokens(&self) -> &[usize; 256] {
        &self.ids
    }
    pub fn duplicate(&self) -> Self {
        Self {
            matrix: self.matrix.clone(),
            ids: self.ids,
        }
    }
    #[inline]
    pub fn scores(&self, x: &State) -> [f32; 256] {
        let mut s = self.matrix[D];
        for (&a, w) in x.iter().zip(&self.matrix) {
            for j in 0..256 {
                s[j] += a * w[j];
            }
        }
        s
    }
    // Fold a diagonal feature metric and multiclass margin update into the
    // original score weights. Inference still uses one 288 by 256 product.
    pub fn teach(&mut self, rows: &[(State, usize)], var: &State) {
        let mut avg = self.duplicate();
        let mut last = vec![0usize; 256];
        let mut step = 0;
        for pass in 0..4 {
            for i in 0..rows.len() {
                let (x, target) = &rows[if pass % 2 == 0 { i } else { rows.len() - 1 - i }];
                let Ok(j) = self.ids.binary_search(target) else {
                    continue;
                };
                let mut scores = self.scores(x);
                let good = scores[j];
                scores[j] = f32::NEG_INFINITY;
                let rival = crate::best(&scores);
                let loss = 1.0 + scores[rival] - good;
                step += 1;
                if loss <= 0. {
                    continue;
                }
                let gradient: State = std::array::from_fn(|i| x[i] / var[i]);
                let n = 1.0 + x.iter().zip(&gradient).map(|(x, y)| x * y).sum::<f32>();
                let delta = (loss.min(3.0)) / (2.0 * n);
                for (c, sign) in [(j, 1.0), (rival, -1.0)] {
                    let elapsed = (step - last[c]) as f32;
                    for r in 0..=D {
                        let before = self.matrix[r][c];
                        avg.matrix[r][c] += elapsed * before;
                        self.matrix[r][c] += sign * delta * if r == D { 1. } else { gradient[r] };
                    }
                    last[c] = step;
                }
            }
        }
        for c in 0..256 {
            for r in 0..=D {
                self.matrix[r][c] = (avg.matrix[r][c]
                    + self.matrix[r][c] * (step - last[c]) as f32)
                    / (step + 1) as f32;
            }
        }
    }
}
impl Packed {
    pub fn ranked(&self, counts: &[u32], order: &[usize]) -> Vec<usize> {
        let mut r = order.to_vec();
        r.sort_by_key(|&i| std::cmp::Reverse(counts[self.first[i]]));
        r
    }
}
