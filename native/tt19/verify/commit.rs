impl Test<'_> {
    fn project(&mut self, l: &mut Lab, y: &State, r: &mut Trial) -> usize {
        let id = self
            .bands
            .pick::<true, false>(&mut l.bound, self.head, &l.h, y);
        r.exact += self.bands.survivors;
        r.visited += self.bands.touched;
        id
    }
    fn verify(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        let warm = pre.map(Cache::fork);
        let mut r = Trial {
            ids: Vec::with_capacity(c.limit),
            ..Trial::default()
        };
        let now = Instant::now();
        team::set(true);
        let mut kv = warm.unwrap_or_else(Cache::new);
        let mut history = c.p.clone();
        let mut trail = compiler::Trail::new(&c.p[..c.p.len() - 1]);
        let mut cost = [0; 6];
        if pre.is_none() {
            for &t in &c.p[..c.p.len() - 1] {
                self.body::<false>(l, Simd, t, &mut kv, &mut cost);
            }
        }
        let prefilled = now.elapsed().as_nanos();
        while r.ids.len() < c.limit {
            let pos = kv.position();
            assert_eq!(pos + 1, history.len());
            let t = *history.last().unwrap();
            let mark = Instant::now();
            let proposal = if r.ids.len() + 1 == c.limit {
                None
            } else if m == EchoPair {
                trail.push(t);
                Some(self.compact(&history, &trail).0)
            } else {
                let (g, gap) = self.branch.fast::<false>(&history);
                (m == WidePair || gap >= 4096).then_some(g)
            }
            .filter(|&g| g != 2);
            r.draft_ns += mark.elapsed().as_nanos();
            let body = Instant::now();
            let next = if let Some(g) = proposal {
                r.pairs += 1;
                let ys = l.panels.step_pair([t, g], &mut kv, &l.tiles, &l.first);
                r.body_ns += body.elapsed().as_nanos();
                let head = Instant::now();
                let a = self.project(l, &ys[0], &mut r);
                let b = if a == g {
                    history.push(a);
                    r.ids.push(a);
                    if m == EchoPair {
                        trail.push(a);
                    }
                    self.project(l, &ys[1], &mut r)
                } else {
                    kv.rewind(pos + 1);
                    r.replay += 1;
                    a
                };
                r.head_ns += head.elapsed().as_nanos();
                b
            } else {
                let y = self.body::<false>(l, Simd, t, &mut kv, &mut cost);
                r.body_ns += body.elapsed().as_nanos();
                let head = Instant::now();
                let a = self.project(l, &y, &mut r);
                r.head_ns += head.elapsed().as_nanos();
                a
            };
            history.push(next);
            r.ids.push(next);
            if next == 2 {
                break;
            }
        }
        team::set(false);
        r.ns = now.elapsed().as_nanos();
        r.start_ns = prefilled;
        assert_eq!(kv.position(), history.len() - 1);
        assert!(r.pairs >= r.replay);
        r
    }
    fn check_pair(&self, l: &Lab, c: &Case) {
        let mut single = prefix(&l.dense, &c.p);
        let mut pair = single.fork();
        team::set(true);
        let mut t = *c.p.last().unwrap();
        for &u in c.p.iter().rev().cycle().take(12) {
            let pos = single.position();
            let y = l.panels.step_pair([t, u], &mut pair, &l.tiles, &l.first);
            for (id, z) in [t, u].into_iter().zip(y) {
                let q = l.panels.step15::<4, false>(
                    id,
                    &mut single,
                    &l.first,
                    &l.tiles,
                    &self.plan,
                    &mut [0; 6],
                );
                assert_eq!(
                    z.map(f32::to_bits),
                    q.map(f32::to_bits),
                    "paired state drift"
                );
                single.same_position(&pair, single.position() - 1);
            }
            if pos % 3 != 0 {
                pair.rewind(pos + 1);
                single.rewind(pos + 1);
            }
            t = u;
        }
        team::set(false);
    }
}
