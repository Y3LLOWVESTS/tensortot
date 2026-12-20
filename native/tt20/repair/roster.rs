pub struct Roster {
    small: Envelope,
    hot: Vec<bool>,
    n: usize,
}
impl Roster {
    pub fn new(h: &Head, p: &Packed, rank: &[usize], labels: &[usize]) -> Self {
        let mut hot = vec![false; U];
        let mut order = Vec::with_capacity(U);
        for r in labels
            .iter()
            .map(|&id| h.row(id))
            .chain(rank.iter().copied())
        {
            if !hot[r] {
                hot[r] = true;
                order.push(r);
            }
        }
        let n = labels.len().max(FIRST).next_multiple_of(32);
        for &r in &order[n..] {
            hot[r] = false;
        }
        // Envelope sorts rows after FIRST by radius. Pack our complete
        // roster explicitly so every learned output keeps its position.
        let mut small = Envelope::new(h, p, rank);
        small.codes.clear();
        small.factors.clear();
        small.order = order[..n].to_vec();
        small.ids = small.order.iter().map(|&r| p.first[r]).collect();
        for rows in small.order.chunks_exact(8) {
            for j in 0..9 {
                small
                    .factors
                    .push(std::array::from_fn(|k| h.unique_scales[rows[k] * 9 + j]));
                for g in 0..8 {
                    small.codes.push(std::array::from_fn(|k| {
                        h.packed[rows[k / 4] * 306 + j * 34 + 2 + g * 4 + k % 4]
                    }));
                }
            }
        }
        println!("Active output bank | {n} unique rows plus request-local exceptions");
        Self { small, hot, n }
    }
    pub fn contains(&self, h: &Head, id: usize) -> bool {
        self.hot[h.row(id)]
    }
    pub fn peek(&mut self, h: &Head, p: &Packed, x: &State, past: &[usize]) -> (usize, f32, usize) {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        self.small.score(&q, 0, self.n);
        let mut winner = usize::MAX;
        let mut peak = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        let mut visit = |id: usize, val: f32| {
            if val > peak || (val == peak && id < winner) {
                second = peak;
                peak = val;
                winner = id;
            } else {
                second = second.max(val);
            }
        };
        for i in 0..self.n {
            visit(self.small.ids[i], self.small.scores[i]);
        }
        let mut seen = [0; 128];
        let mut n = 0;
        for &t in past {
            let r = h.row(t);
            if self.hot[r] || seen[..n].contains(&r) {
                continue;
            }
            seen[n] = r;
            n += 1;
            let mut a = [0.];
            fast_project(
                &h.packed[306 * r..][..306],
                &h.unique_scales[9 * r..][..9],
                &q,
                &mut a,
            );
            visit(p.first[r], a[0]);
        }
        (winner, peak - second, n + self.n)
    }
}
