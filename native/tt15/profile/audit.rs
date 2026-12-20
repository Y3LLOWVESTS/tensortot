impl Test<'_> {
    fn profile(&mut self, l: &mut Lab, cases: &[Case], out: &Path) {
        let mut rows = String::from(
            "mode\tn\tqkv_us\tattention_us\to_us\tgate_us\tsilu_us\tdown_us\thead_us\n",
        );
        team::set(true);
        for m in MODES.iter().copied().skip(2) {
            let mut cost = [0; 6];
            let mut ns = 0;
            let mut n = 0;
            for c in cases.iter().take(6) {
                let mut k = prefix(&l.dense, &c.p);
                let mut t = *c.p.last().unwrap();
                for _ in 0..c.limit {
                    let y = self.body::<true>(l, m, t, &mut k, &mut cost);
                    let start = Instant::now();
                    t = if m == Sketch || m == Quick {
                        self.proj.pick(&mut l.bound, self.head, &y, 3.)
                    } else if m == Bound {
                        self.filter.pick::<false>(&mut l.bound, self.head, &l.h, &y)
                    } else {
                        self.bands
                            .pick::<true, false>(&mut l.bound, self.head, &l.h, &y)
                    };
                    ns += start.elapsed().as_nanos();
                    n += 1;
                    if m == Bound {
                        assert_eq!(l.h.pick(&y), t);
                        assert_eq!(
                            self.filter.pick::<true>(&mut l.bound, self.head, &l.h, &y),
                            t
                        );
                    }
                    if t == 2 {
                        break;
                    }
                }
            }
            write!(rows, "{m:?}\t{n}").unwrap();
            for v in cost.into_iter().chain([ns]) {
                write!(rows, "\t{:.3}", v as f64 / n as f64 / 1000.).unwrap();
            }
            rows.push('\n');
        }
        team::set(false);
        fs::write(out.join("profile.tsv"), rows).unwrap();
    }
}
