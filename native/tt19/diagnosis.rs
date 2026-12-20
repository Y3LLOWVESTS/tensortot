include!("../tt18/relay/audit.rs");

impl Test<'_> {
    fn compact(&self, p: &[usize], h: &compiler::Trail) -> (usize, bool) {
        let f = &self.student.fields;
        let (id, gap, e) = self.packed.predict(f, h);
        if gap > e {
            let a = echo(p, id, gap - e);
            if a == echo(p, id, gap + e) {
                return (a, false);
            }
        }
        let (o, g) = proposal(f, h);
        (echo(p, o, g), true)
    }
    // Read-only diagnostic, run after the measured generations. No model
    // state or training data can be modified here.
    fn diagnose(&self, samples: &[(String, Vec<usize>, Vec<usize>)], out: &Path) {
        use std::collections::BTreeMap;
        let f = &self.student.fields;
        let mut audit=String::from("case\tn\techo\toutside\tunseen_outside\tmiss_outside\tmiss_inside\tfirst\tfirst_outside\tfirst_unseen\ttop8\tpack_rescores\tblock2\tblock4\tblock8\tbranch\tbranch2\tstrong\tstrong_right\trescued\tregressed\tprune\tbranch_outside\tbranch_first\n");
        let mut slots = BTreeMap::new();
        let mut collisions = 0;
        let mut n = 0;
        for (name, input, ids) in samples {
            let mut p = input.clone();
            let mut h = compiler::Trail::new(&p[..p.len() - 1]);
            let mut a = [0usize; 11];
            let mut votes = [0usize; 9];
            let mut pending = false;
            let mut blocks = [0usize; 3];
            let mut used = [0usize; 3];
            for (i, &gold) in ids.iter().enumerate() {
                h.push(*p.last().unwrap());
                let (o, g) = proposal(f, &h);
                let e = echo(&p, o, g);
                let (compact, retry) = self.compact(&p, &h);
                assert_eq!(compact, e);
                let bank = f.ids.iter().position(|&x| x == gold);
                let absent = bank.is_none();
                let unseen = absent && !p.contains(&gold);
                let top = bank.is_some_and(|j| {
                    let y = f.scores(0, &h, None);
                    y.iter()
                        .enumerate()
                        .filter(|&(k, &v)| v > y[j] || (v == y[j] && k < j))
                        .count()
                        < 8
                });
                let wrong = e != gold;
                let (id, gap) = self.branch.pick(&p);
                assert_eq!(self.branch.fast::<false>(&p), (id, gap));
                let ok = id == gold;
                votes[6] += (self.branch.fast::<true>(&p).0 == gold) as usize;
                votes[7] += (!self.branch.contains(gold)) as usize;
                if !ok && votes[8] == 0 {
                    votes[8] = i + 1;
                }
                if !pending {
                    votes[1] += 1;
                    pending = ok;
                } else {
                    pending = false;
                }
                votes[0] += ok as usize;
                votes[2] += (gap >= 4096) as usize;
                votes[3] += (gap >= 4096 && ok) as usize;
                votes[4] += (wrong && ok) as usize;
                votes[5] += (!wrong && !ok) as usize;
                if a[6] == 0 && wrong {
                    a[6] = i + 1;
                    a[7] = absent as usize;
                    a[8] = unseen as usize;
                }
                for (k, b) in [
                    true,
                    !wrong,
                    absent,
                    unseen,
                    absent && wrong,
                    !absent && wrong,
                    false,
                    false,
                    false,
                    top,
                    retry,
                ]
                .into_iter()
                .enumerate()
                {
                    a[k] += b as usize;
                }
                for (k, cap) in [2, 4, 8].into_iter().enumerate() {
                    if used[k] == 0 {
                        blocks[k] += 1;
                    }
                    used[k] += 1;
                    if wrong || used[k] == cap {
                        used[k] = 0;
                    }
                }
                let counts = slots.entry(f.signature(&h)).or_insert_with(BTreeMap::new);
                *counts.entry(gold).or_insert(0usize) += 1;
                p.push(gold);
                n += 1;
            }
            audit.push_str(name);
            for v in a.into_iter().chain(blocks).chain(votes) {
                write!(audit, "\t{v}").unwrap();
            }
            audit.push('\n');
        }
        for counts in slots.values() {
            collisions += counts.values().sum::<usize>() - counts.values().max().unwrap();
        }
        println!("Orbit input signatures | {} distinct | {collisions} unavoidable misses in {n} for a slot-only rule",slots.len());
        fs::write(out.join("diagnosis.tsv"), audit).unwrap();
    }
}
