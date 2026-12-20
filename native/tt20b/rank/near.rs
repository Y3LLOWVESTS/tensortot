// The training prefixes are generated independently of evaluation.
// Replace rare repeated output IDs with relative copy actions. Score
// each feature as before. An unavailable offset falls back to the last ID.
impl Lessons {
    pub fn pointer(&mut self) -> Branch {
        let mut counts = vec![0usize; self.labels.len()];
        for (_, g) in &self.data {
            counts[*g] += 1;
        }
        let start = self.labels.len();
        self.labels.extend(32000..32016);
        let mut replaced = 0;
        for (p, g) in &mut self.data {
            if counts[*g] <= 128 {
                if let Some(i) = p.iter().rev().take(16).position(|&t| t == self.labels[*g]) {
                    *g = start + i;
                    replaced += 1;
                }
            }
        }
        println!("Pointer | {replaced} training choices encoded as a relative copy");
        self.train(6)
    }
    pub fn rank(&self, l: &mut Lab, head: &Head) -> Vec<usize> {
        let mut loss = vec![f32::INFINITY; head::ROWS];
        let mut kv = Cache::new();
        let mut last = None;
        let mut previous = 0;
        let mut checks = 0;
        team::set(true);
        for (i, (p, g)) in self.data.iter().enumerate() {
            let t = *p.last().unwrap();
            if i == 0 || p.len() != previous + 1 || last != Some(t) {
                kv = prefix(&l.dense, p);
            }
            let z = l.exact(t, &mut kv);
            let id = self.labels[*g];
            previous = p.len();
            last = Some(id);
            if i % 2 == 0 {
                let observed = l.h.pick(&z);
                assert_eq!(id, observed);
                let peak = l.h.scores[head.row(id)];
                for (r, v) in loss.iter_mut().zip(&l.h.scores) {
                    *r = r.min(peak - *v);
                }
                checks += 1;
            }
        }
        team::set(false);
        let mut order: Vec<_> = (0..head::ROWS).collect();
        // Any winner, including an odd-numbered training decision, ranks first.
        for &id in &self.labels {
            loss[head.row(id)] = -1.;
        }
        order.sort_unstable_by(|&i, &j| loss[i].total_cmp(&loss[j]).then(i.cmp(&j)));
        println!("Teacher coverage | {checks} full score vectors | gap at 1536, 2048, 3072, 4096: {:.2} {:.2} {:.2} {:.2}",loss[order[1535]],loss[order[2047]],loss[order[3071]],loss[order[4095]]);
        order.into_iter().map(|r| l.h.token16(r)).collect()
    }
}
impl Branch {
    pub fn choose(&self, p: &[usize], t: &model::Address) -> usize {
        let (x, _) = self.fast::<true>(p, t);
        if x < 32000 {
            x
        } else {
            p.iter()
                .rev()
                .nth(x - 32000)
                .copied()
                .unwrap_or_else(|| *p.last().unwrap())
        }
    }
}
