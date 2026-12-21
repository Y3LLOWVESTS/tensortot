// Fixed recipes. No scanning or changes to the saved model profiles.
fn recipe(which: usize) -> Variant {
    let text = if which == 0 {
        include_str!("../../research-models/profiles/tt24-suffix-blend-wide.tsv")
    } else {
        include_str!("../../research-models/profiles/tt25-frontier-gradient-wide.tsv")
    };
    let id = text.lines().nth(1).unwrap().split('\t').nth(2).unwrap();
    let v = if which == 0 {
        Variant::parse(&format!("{id}-a4-c2-t0-g0-e0"))
    } else {
        Variant::parse(id)
    };
    assert_eq!((v.c.family, v.c.repair), (3, 0));
    v
}
include!("votes.rs");
fn learn(samples: &[branch::Sample]) -> field21::Field {
    let mem = context::Memory::fit(&samples);
    field21::Field::train(&samples, &mem, field21::Motion::Gate)
}
#[derive(Default)]
struct Trail {
    h: Carry,
    g: field21::Carry,
}
impl Trail {
    fn add(&mut self, m: &Model26, t: usize, gate: bool) {
        self.h.push(t, &m.f.anchors, &m.f.drives);
        if gate {
            m.g.advance(&mut self.g, t);
        }
    }
}
struct Model26<'a> {
    f: Fields,
    branch: branch::Branch,
    address: model::Address,
    labels: Vec<usize>,
    g: field21::Field,
    plan: model::Plan,
    bands: head::Bands,
    head: &'a Head,
}
impl Model26<'_> {
    fn predict(&self, h: &Trail, s: &mut Scratch, v: Variant, gate: bool) -> (usize, u32) {
        let base = select(&self.f, &h.h, v, s, None);
        if !gate {
            return (base.token, base.margin);
        }
        // Apply the long-context logit residual to competitors with appreciable support.
        let x = h.h.vector(&self.f.drives);
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        let mut second = f32::NEG_INFINITY;
        let threshold = s.score[base.token] / 32;
        for &id in &s.touched {
            let id = id as usize;
            let raw = s.score[id];
            if raw < threshold {
                continue;
            }
            let vote = if v.gain == 0 {
                raw
            } else {
                self.f.readout.correct(id, &x, raw, v.gain as i32)
            };
            let score = (vote as f32).ln() + self.g.adjustment(&h.g, id);
            if score > best.0 || (score == best.0 && id < best.1) {
                second = best.0;
                best = (score, id);
            } else {
                second = second.max(score);
            }
        }
        (best.1, ((best.0 - second) * 1000.) as u32)
    }
    fn draft(&self, p: &Case, v: Variant, gate: bool, mix: bool) -> Vec<usize> {
        let mut past = if mix { p.p.clone() } else { vec![] };
        let mut h = Trail::default();
        let mut s = Scratch::new();
        let mut ids = Vec::with_capacity(p.limit);
        for &t in &p.p {
            h.add(self, t, gate);
        }
        for _ in 0..p.limit {
            let t = if mix {
                let id = self.combine(&h, &mut s, v, &past);
                past.push(id);
                id
            } else {
                self.predict(&h, &mut s, v, gate).0
            };
            ids.push(t);
            h.add(self, t, gate);
            if t == 2 {
                break;
            }
        }
        ids
    }
    fn body(&self, l: &Lab, t: usize, k: &mut Cache) -> State {
        l.panels
            .step15::<4, false>(t, k, &l.first, &l.tiles, &self.plan, &mut [0; 6])
    }
    fn checked(&mut self, l: &mut Lab, p: &Case, v: Variant, kind: usize) -> Stats {
        let start = Instant::now();
        team::set(true);
        let mut z = Stats::default();
        let mut k = Cache::new();
        let mut h = Trail::default();
        let mut s = Scratch::new();
        let mut t = *p.p.last().unwrap();
        for &id in &p.p[..p.p.len() - 1] {
            self.body(l, id, &mut k);
        }
        z.pre = start.elapsed().as_nanos();
        let gate = kind == 2;
        let mark = Instant::now();
        if kind > 0 {
            for &id in &p.p {
                h.add(self, id, gate);
            }
        }
        z.draft += mark.elapsed().as_nanos();
        while z.ids.len() < p.limit {
            let mark = Instant::now();
            let (hint, gap) = if kind > 0 {
                self.predict(&h, &mut s, v, gate)
            } else {
                (0, 0)
            };
            z.draft += mark.elapsed().as_nanos();
            let mark = Instant::now();
            let pair = gate && gap >= 1800 && hint != 2 && z.ids.len() + 1 < p.limit;
            let pos = k.position();
            let (y, second) = if pair {
                z.tried += 1;
                let [a, b] = l.panels.step_pair([t, hint], &mut k, &l.tiles, &l.first);
                (a, Some(b))
            } else {
                (self.body(l, t, &mut k), None)
            };
            z.body += mark.elapsed().as_nanos();
            let mark = Instant::now();
            t = if kind == 0 {
                self.bands
                    .pick::<true, false>(&mut l.bound, self.head, &l.h, &y)
            } else {
                self.bands
                    .seeded::<true, false>(&mut l.bound, self.head, &l.h, &y, hint)
            };
            z.head += mark.elapsed().as_nanos();
            z.ids.push(t);
            if kind > 0 {
                z.changed += usize::from(t != hint);
                z.proposals += 1;
                let mark = Instant::now();
                h.add(self, t, gate);
                z.draft += mark.elapsed().as_nanos();
            }
            if let Some(y2) = second {
                if hint == t {
                    z.kept += 1;
                    let mark = Instant::now();
                    t = self
                        .bands
                        .pick::<true, false>(&mut l.bound, self.head, &l.h, &y2);
                    z.head += mark.elapsed().as_nanos();
                    z.ids.push(t);
                    let mark = Instant::now();
                    h.add(self, t, gate);
                    z.draft += mark.elapsed().as_nanos();
                } else {
                    k.rewind(pos + 1);
                }
            }
            assert_eq!(k.position() + 1, p.p.len() + z.ids.len());
            if t == 2 {
                break;
            }
        }
        drop(k);
        drop(s);
        team::set(false);
        z.ns = start.elapsed().as_nanos();
        z
    }
}
#[derive(Default)]
struct Stats {
    ids: Vec<usize>,
    ns: u128,
    pre: u128,
    draft: u128,
    body: u128,
    head: u128,
    changed: usize,
    proposals: usize,
    tried: usize,
    kept: usize,
}
include!("reverse.rs");
