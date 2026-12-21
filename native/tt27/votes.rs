impl Model26<'_> {
    // Separate residual vote sources. Restore tokens omitted by the original
    // shortlist when the first-layer attention classifier supports them.
    fn combine(&self, h: &Trail, s: &mut Scratch, v: Variant, past: &[usize]) -> usize {
        let base = select(&self.f, &h.h, v, s, None);
        let mut votes = [0i32; 1024];
        self.branch.add_votes(past, &self.address, &mut votes);
        let peak = s.score[base.token];
        let x = h.h.vector(&self.f.drives);
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        let mut visit = |id: usize, mass: i32, delta: i32| {
            let vote = if v.gain == 0 {
                mass
            } else {
                self.f.readout.correct(id, &x, mass, v.gain as i32)
            };
            let score = (vote as f32).ln() + self.g.adjustment(&h.g, id) + delta as f32 / 1450.;
            if score > best.0 || (score == best.0 && id < best.1) {
                best = (score, id);
            }
        };
        for &id in &s.touched {
            let id = id as usize;
            let delta = votes[self.labels[id]];
            if s.score[id] >= peak / 32 || delta > 512 {
                visit(id, s.score[id], delta);
            }
        }
        for (i, &delta) in votes[..self.branch.size()].iter().enumerate() {
            if delta <= 512 {
                continue;
            }
            let id = self.branch.vocabulary()[i];
            if s.score[id] == 0 {
                visit(id, (peak / 32).max(1), delta);
                s.touched.push(id as u16);
            }
        }
        best.1
    }
}
