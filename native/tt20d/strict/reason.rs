impl Branch {
    // Called offline only at the first disagreement, while both histories still agree.
    pub fn reason(
        &self,
        p: &[usize],
        table: &model::Address,
        gold: usize,
        width: usize,
    ) -> &'static str {
        let Some(index) = self.labels.iter().position(|&t| t == gold) else {
            return "outside";
        };
        for bucket in addressed(p, table, self.mode) {
            let v = &self.votes[bucket];
            if (0..width).any(|j| v.id[j] as usize == index && v.score[j] != 0) {
                return "outscored";
            }
        }
        "no_vote"
    }
}
