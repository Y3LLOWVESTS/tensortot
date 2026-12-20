fn threshold(m: Mode) -> f32 {
    match m {
        Relay20 => 0.20,
        Relay55 => 0.55,
        Relay95 => 0.95,
        _ => unreachable!(),
    }
}
fn proposal(fields: &compiler::Tables, h: &compiler::Trail) -> (usize, f32) {
    let y = fields.scores(0, h, None);
    let mut peak = f32::NEG_INFINITY;
    let mut second = peak;
    let mut j = 0;
    for (i, &v) in y.iter().enumerate() {
        if v > peak {
            second = peak;
            peak = v;
            j = i;
        } else if v > second {
            second = v;
        }
    }
    (fields.ids[j], peak - second)
}
impl Test<'_> {
    fn audit(&mut self, l: &mut Lab, warm: &[Case], hold: &[Case], out: &Path) {
        let s = self.student;
        let mut log=String::from("set\tn\tfold\torbit\ttwin\trelay20\trelay55\trelay95\tskip20\tskip55\tskip95\treachable\n");
        team::set(true);
        for (set, cases) in [
            ("warm", warm),
            ("previous", &hold[..hold.len().min(8)]),
            ("new", &hold[hold.len().min(8)..]),
        ] {
            if cases.is_empty() {
                continue;
            }
            let mut count = [0usize; 11];
            for c in cases {
                let mut k = prefix(&l.dense, &c.p);
                let mut one = k.fork();
                let mut shadow = k.fork();
                let mut h = compiler::Trail::new(&c.p[..c.p.len() - 1]);
                let mut t = *c.p.last().unwrap();
                for _ in 0..c.limit {
                    h.push(t);
                    let (e, a) = l.panels.context(t, &mut one, &s.folded.first, &l.tiles);
                    l.panels.remember17(t, &mut shadow, &s.folded.first);
                    shadow.check17(&one);
                    let partial = fold::partial(&s.folded, t, &e, &a);
                    let f = s.rank.tokens()[best(&partial)];
                    let (o, gap) = proposal(&s.fields, &h);
                    let v = s.fields.pick(3, &h, Some(partial));
                    let y = l.dense.step(t, &mut k);
                    let gold = l.h.pick(&y);
                    count[0] += 1;
                    count[1] += (f == gold) as usize;
                    count[2] += (o == gold) as usize;
                    count[3] += (v == gold) as usize;
                    for (i, m) in [Relay20, Relay55, Relay95].into_iter().enumerate() {
                        let skip = gap >= threshold(m);
                        let id = if skip { o } else { v };
                        count[4 + i] += (id == gold) as usize;
                        count[7 + i] += skip as usize;
                    }
                    count[10] += s.fields.ids.contains(&gold) as usize;
                    t = gold;
                    if t == 2 {
                        break;
                    }
                }
            }
            log.push_str(set);
            for n in count {
                write!(log, "\t{n}").unwrap();
            }
            log.push('\n');
            println!(
                "{set} | {} cache writes verified | Fold {} Orbit {} Twin {} | Relay {:?}",
                count[0],
                count[1],
                count[2],
                count[3],
                &count[4..7]
            );
        }
        team::set(false);
        fs::write(out.join("audit.tsv"), log).unwrap();
    }
}
