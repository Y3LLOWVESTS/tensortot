use super::*;
pub struct Student {
    pub fields: compiler::Tables,
    pub wide: bridge::Bridge,
    pub depth: [bridge::Bridge; 5],
    pub corrections: fold::Corrections,
    pub folded: fold::Fold,
    pub winners: head::Direct,
    pub larger: head::Direct,
    pub rank: head::Direct,
    pub freq: Vec<(usize, usize, usize)>,
}
impl Lab<'_> {
    pub fn early(&mut self, t: usize, kv: &mut Cache) -> State {
        self.panels
            .resume::<3, 0, 0>(t, kv, &self.table, &self.first, &mut self.tiles, |_| {})
    }
    pub fn exact(&mut self, t: usize, kv: &mut Cache) -> State {
        self.dense
            .striped::<false, true, false>(t, kv, &self.table, &self.first, &mut self.tiles)
    }
    pub fn fine(&mut self, t: usize, kv: &mut Cache) -> State {
        self.panels
            .striped::<true, true, false>(t, kv, &self.table, &self.first, &mut self.tiles)
    }
}
pub fn train_more(lab: &mut Lab, head: &Head, v: &[&str], cases: &[Case]) -> Student {
    use std::collections::BTreeMap;
    let mut fit = bridge::Fit::new();
    let mut ladder: [bridge::Fit; 5] = std::array::from_fn(|_| bridge::Fit::new());
    let mut counts = vec![0u32; 32000];
    let mut samples = Vec::new();
    let mut traj = Vec::new();
    let mut examples = Vec::new();
    let mut trans = BTreeMap::new();
    team::set(true);
    for noun in ["dog", "boy", "girl", "cat", "bird", "man", "friend", "fish"] {
        for end in [
            "went to the",
            "was very",
            "sat by the",
            "had a",
            "saw a",
            "went under the",
            "was in the",
            "found a",
        ] {
            let p = words(v, &format!("The little {noun} {end}"));
            assert!(
                cases.iter().all(|c| c.p != p),
                "training and evaluation overlap"
            );
            let mut t = *p.last().unwrap();
            let mut hist = compiler::Trail::new(&p[..p.len() - 1]);
            let mut kv = prefix(&lab.dense, &p);
            let mut shallow = kv.fork();
            let mut akv = kv.fork();
            let mut dkv = kv.fork();
            for step in 0..64 {
                let (e, a) = lab.panels.context(t, &mut akv, &lab.first, &lab.tiles);
                traj.push((t, step == 0, e, a));
                let z = lab.early(t, &mut shallow);
                let y = lab.exact(t, &mut kv);
                lab.panels
                    .depth::<false, 5>(t, &mut dkv, &lab.first, &lab.tiles, |j, x| {
                        ladder[j].add(&x, &y)
                    });
                let id = lab.bound.pick(&y);
                counts[id] += 1;
                hist.push(t);
                examples.push(compiler::Sample {
                    history: hist,
                    target: id,
                    state: y,
                });
                *trans.entry((t, id)).or_insert(0usize) += 1;
                fit.add(&z, &y);
                samples.push((z, id));
                if id == 2 {
                    break;
                }
                t = id;
            }
        }
    }
    team::set(false);
    let order = lab.h.ranked(&counts, &lab.fit.order);
    let map = fit.finish();
    let larger = head::Direct::new(head, &lab.h, &lab.fit.order, &map);
    let mut rank = head::Direct::new(head, &lab.h, &order, &map);
    let mut var = [0.0; 288];
    for (x, _) in &samples {
        for j in 0..288 {
            var[j] += x[j] * x[j];
        }
    }
    for x in &mut var {
        *x = *x / samples.len() as f32 + 0.01;
    }
    let winners = rank.duplicate();
    rank.teach(&samples, &var);
    let mut freq = vec![(0, 0, 0); 32000];
    for ((t, id), n) in trans {
        let (winner, h, total) = freq[t];
        freq[t] = if n > h {
            (id, n, total + n)
        } else {
            (winner, h, total + n)
        };
    }
    println!(
        "Distillation | {} steps from 64 separate starts | {} distinct winners | frozen",
        samples.len(),
        counts.iter().filter(|&&n| n != 0).count()
    );
    team::set(true);
    let folded = fold::Fold::new(lab, &rank);
    let fields = compiler::fit(lab, head, &folded, &rank, &examples, &traj);
    let corrections = folded.learn(&traj, &samples);
    team::set(false);
    Student {
        fields,
        larger,
        rank,
        freq,
        folded,
        corrections,
        wide: map,
        depth: ladder.map(|x| x.finish()),
        winners,
    }
}
pub fn choice(d: &head::Direct, z: &State) -> (usize, f32) {
    let s = d.scores(z);
    let mut a = f32::NEG_INFINITY;
    let mut b = a;
    let mut w = 0;
    for (j, &v) in s.iter().enumerate() {
        if v > a {
            b = a;
            a = v;
            w = j;
        } else if v > b {
            b = v;
        }
    }
    (d.tokens()[w], a - b)
}
