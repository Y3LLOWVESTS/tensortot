impl Test<'_> {
    fn audit(&mut self, l: &mut Lab, warm: &[Case], hold: &[Case], out: &Path) {
        let mut log=String::from("set\tn\tin_fold\tin_field\tfold\torbit\tshift\tflat\ttwin\tsaved\tlost\tspan\trun_max\n");
        let s = self.student;
        for (set, cases) in [("warm", warm), ("holdout", hold)] {
            if cases.is_empty() {
                continue;
            }
            team::set(true);
            let mut hits = [0usize; 11];
            let mut longest = 0;
            for c in cases {
                let mut k = prefix(&l.dense, &c.p);
                let mut one = k.fork();
                let mut streak = 0;
                let mut h = compiler::Trail::new(&c.p[..c.p.len() - 1]);
                let mut t = *c.p.last().unwrap();
                for _ in 0..c.limit {
                    h.push(t);
                    let (e, a) = l.panels.context(t, &mut one, &s.folded.first, &l.tiles);
                    let partial = fold::partial(&s.folded, t, &e, &a);
                    let candidate = s.rank.tokens()[best(&partial)];
                    let y = l.dense.step(t, &mut k);
                    let gold = l.h.pick(&y);
                    let f = candidate == gold;
                    let v = s.fields.pick(3, &h, Some(partial)) == gold;
                    streak = if v { streak + 1 } else { 0 };
                    longest = longest.max(streak);
                    let marks = [
                        true,
                        s.rank.tokens().contains(&gold),
                        s.fields.ids.contains(&gold),
                        f,
                        s.fields.pick(0, &h, None) == gold,
                        s.fields.pick(1, &h, None) == gold,
                        s.fields.pick(2, &h, None) == gold,
                        v,
                        v && !f,
                        f && !v,
                        self.span.choose(&s.folded, t, &e, &a, &s.fields, &h) == gold,
                    ];
                    for (dst, b) in hits.iter_mut().zip(marks) {
                        *dst += b as usize;
                    }
                    t = gold;
                    if t == 2 {
                        break;
                    }
                }
            }
            team::set(false);
            log.push_str(set);
            for v in hits.into_iter().chain([longest]) {
                write!(log, "\t{v}").unwrap();
            }
            log.push('\n');
            println!("{set} fixed histories | {} choices | reachable {} to {} | Fold {} Orbit {} Shift {} Flat {} Twin {}",hits[0],hits[1],hits[2],hits[3],hits[4],hits[5],hits[6],hits[7]);
        }
        fs::write(out.join("audit.tsv"), log).unwrap();
    }
}
