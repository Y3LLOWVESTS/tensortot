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
fn echo(p: &[usize], original: usize, gap: f32) -> usize {
    let n = p.len();
    if n < 3 {
        return original;
    }
    let (mut longest, mut id) = (1, original);
    for end in (2..n).rev() {
        if p[end - 1] != p[n - 1] || p[end - 2] != p[n - 2] {
            continue;
        }
        let mut k = 2;
        while k < end.min(n - end + 1) && p[end - k - 1] == p[n - k - 1] {
            k += 1;
        }
        if k > longest {
            longest = k;
            id = p[end];
        }
    }
    if id == 1 || id == 2 || longest < 2 || gap > 0.28 * (longest - 1).min(4) as f32 {
        original
    } else {
        id
    }
}
impl Test<'_> {
    fn audit(&mut self, l: &mut Lab, warm: &[Case], hold: &[Case], out: &Path) {
        let f = &self.student.fields;
        let mut log = String::from(
            "group\tn\torbit\techo\tsaved\tlost\toutside\tseen_outside\trecovered_outside\n",
        );
        for (name, cases) in [("warm", warm), ("holdout", hold)] {
            if cases.is_empty() {
                continue;
            }
            let mut counts = [0usize; 8];
            for c in cases {
                let mut p = c.p.clone();
                let mut k = prefix(&l.dense, &p);
                let mut h = compiler::Trail::new(&p[..p.len() - 1]);
                for _ in 0..c.limit {
                    let t = *p.last().unwrap();
                    h.push(t);
                    let (o, g) = proposal(f, &h);
                    let e = echo(&p, o, g);
                    let gold = l.h.pick(&l.dense.step(t, &mut k));
                    let outside = !f.ids.contains(&gold);
                    for (v, b) in counts.iter_mut().zip([
                        true,
                        o == gold,
                        e == gold,
                        o != gold && e == gold,
                        o == gold && e != gold,
                        outside,
                        outside && p.contains(&gold),
                        outside && e == gold,
                    ]) {
                        *v += b as usize;
                    }
                    if gold == 2 {
                        break;
                    }
                    p.push(gold);
                }
            }
            log.push_str(name);
            for x in counts {
                write!(log, "\t{x}").unwrap();
            }
            log.push('\n');
        }
        print!("{log}");
        fs::write(out.join("audit.tsv"), log).unwrap();
    }
}
