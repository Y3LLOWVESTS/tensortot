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
include!("recursive.rs");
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
        let mut differential = Differential::default();
        for &t in &p.p {
            h.add(self, t, gate);
        }
        for _ in 0..p.limit {
            let t = if mix {
                let id = self.combine(&h, &mut s, v, &past);
                past.push(id);
                id
            } else {
                { let base = self.predict(&h, &mut s, v, gate).0; if gate { base } else { differential.rank(&s, base, 2) } }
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
pub fn direct(
    l: &mut Lab,
    head: &Head,
    all: &[Case],
    v: &[&str],
    cache: &Path,
    out: &Path,
    mode: &str,
) {
    let start = Instant::now();
    let f = Fields::fit(cache, all, v, l.dense.field_drives());
    let (lessons, samples) = branch::Lessons::restore(l, all, cache);
    let branch = lessons.train(6);
    let mut labels = vec![1023; VOC];
    for (i, &t) in branch.vocabulary().iter().enumerate() {
        labels[t] = i;
    }
    assert!(branch.size() < 1024);
    let mut m = Model26 {
        branch,
        address: lessons.tables,
        labels,
        f,
        g: learn(&samples),
        plan: model::Plan::new(&l.dense),
        bands: head::Bands::new(&l.bound),
        head,
    };
    println!("Fit {:.2}s", start.elapsed().as_secs_f64());
    let r = references(
        l,
        all.iter()
            .filter(|p| mode == "full" || STRESS.contains(&p.label.as_str()) || p.set == "dev")
            .take(if mode == "micro" { 3 } else { all.len() }),
    );
    let n: usize = r.iter().map(|a| a.gold.len()).sum();
    let dense = n as f64 / r.iter().map(|a| a.dense).sum::<f64>();
    let team = n as f64 / r.iter().map(|a| a.team).sum::<f64>();
    println!(
        "{} starts | {} decisions | Dense {:.1} | TeamDense {:.1} | 400x {:.3} us",
        r.len(),
        n,
        dense,
        team,
        2500. / dense
    );
    let mut log=String::from("case\tmode\tpass\tcount\tns\tmatch\tfirst_error\tprefill_ns\tdraft_ns\tbody_ns\thead_ns\tchanged\tproposals\tpairs\tkept\tids\n");
    let mut audit = String::from(
        "case\tmodel\tdecisions\thits\tgate_hits\tfixed\tlost\tcovered\tmix_hits\tmix_covered\n",
    );
    for a in &r {
        for (name, time) in [("Dense", a.dense), ("TeamDense", a.team)] {
            writeln!(
                log,
                "{}\t{name}\t0\t{}\t{}\t1\t0\t0\t0\t0\t0\t0\t0\t0\t0\t{:?}",
                a.p.label,
                a.gold.len(),
                (time * 1e9).round() as u128,
                a.gold
            )
            .unwrap();
        }
    }
    for i in 0..2 {
        let v = recipe(i);
        let mut sum = [0; 7];
        for a in &r {
            let mut h = Trail::default();
            let mut s = Scratch::new();
            let mut past = a.p.p.clone();
            let mut counts = [0; 7];
            let mut diff1 = Differential::default();
            let mut diff2 = Differential::default();
            let mut dh = [0usize; 2];
            for &t in &a.p.p {
                h.add(&m, t, true);
            }
            for &t in &a.gold {
                let base = m.predict(&h, &mut s, v, false).0;
                let plain = base == t;
                dh[0] += usize::from(diff1.rank(&s, base, 1) == t);
                dh[1] += usize::from(diff2.rank(&s, base, 2) == t);
                let gate = m.predict(&h, &mut s, v, true).0 == t;
                let covered = s.touched.contains(&(t as u16));
                let mix = m.combine(&h, &mut s, v, &past) == t;
                let mc = s.touched.contains(&(t as u16));
                past.push(t);
                for (j, b) in [
                    plain,
                    gate,
                    !plain && gate,
                    plain && !gate,
                    covered,
                    mix,
                    mc,
                ]
                .into_iter()
                .enumerate()
                {
                    counts[j] += usize::from(b);
                    sum[j] += usize::from(b);
                }
                h.add(&m, t, true);
            }
            writeln!(
                audit,
                "{}\tTT{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                a.p.label,
                i + 24,
                a.gold.len(),
                counts[0],
                counts[1],
                counts[2],
                counts[3],
                counts[4],
                counts[5],
                counts[6]
            )
            .unwrap();
        }
        println!(
            "TT{} | plain {} gate {} | fixed {} lost {} covered {} mix {} mix-cover {}",
            i + 24,
            sum[0],
            sum[1],
            sum[2],
            sum[3],
            sum[4],
            sum[5],
            sum[6]
        );
    }
    atomic(&out.join("audit.tsv"), &audit);
    let modes = [
        "TT24", "TT25", "Gate24", "Gate25", "Simd", "Proof24", "Proof25", "Pair24", "Pair25",
        "Mix24", "Mix25",
    ];
    let mut totals = [[0u128; 11]; 11];
    let reps = if mode == "full" { 1 } else { 2 };
    for (i, a) in r.iter().enumerate() {
        for pass in 0..reps {
            for offset in 0..modes.len() {
                let j = (i + if pass == 0 {
                    offset
                } else {
                    modes.len() - 1 - offset
                }) % modes.len();
                let v = recipe(if j < 4 { j % 2 } else { (j + 1) % 2 });
                let z = if j < 4 || j >= 9 {
                    let mark = Instant::now();
                    let mut ids = Vec::new();
                    for _ in 0..12 {
                        ids = black_box(m.draft(a.p, v, j >= 2, j >= 9));
                    }
                    Stats {
                        ids,
                        ns: mark.elapsed().as_nanos() / 12,
                        ..Stats::default()
                    }
                } else {
                    m.checked(
                        l,
                        a.p,
                        v,
                        if j == 4 {
                            0
                        } else if j <= 6 {
                            1
                        } else {
                            2
                        },
                    )
                };
                let same = z.ids == a.gold;
                let first = if same {
                    0
                } else {
                    1 + z
                        .ids
                        .iter()
                        .zip(&a.gold)
                        .take_while(|(t, w)| t == w)
                        .count()
                };
                writeln!(
                    log,
                    "{}\t{}\t{pass}\t{}\t{}\t{}\t{first}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
                    a.p.label,
                    modes[j],
                    z.ids.len(),
                    z.ns,
                    usize::from(same),
                    z.pre,
                    z.draft,
                    z.body,
                    z.head,
                    z.changed,
                    z.proposals,
                    z.tried,
                    z.kept,
                    z.ids
                )
                .unwrap();
                for (k, val) in [
                    z.ids.len() as u128,
                    z.ns,
                    same as u128,
                    z.pre,
                    z.draft,
                    z.body,
                    z.head,
                    z.changed as u128,
                    z.proposals as u128,
                    z.tried as u128,
                    z.kept as u128,
                ]
                .into_iter()
                .enumerate()
                {
                    totals[j][k] += val;
                }
            }
        }
    }
    atomic(&out.join("replies.tsv"), &log);
    for (name, t) in modes.iter().zip(totals) {
        let rate = t[0] as f64 * 1e9 / t[1] as f64;
        let us = |j: usize| t[j] as f64 / t[0] as f64 / 1000.;
        println!("{name} {:.1} tok/s {:.2}x Dense {:.2}x Team | {}/{} | pre/draft/body/head {:.2}/{:.2}/{:.2}/{:.2} us | corrected {}/{} pairs {}/{}",rate,rate/dense,rate/team,t[2],r.len()*reps,us(3),us(4),us(5),us(6),t[7],t[8],t[10],t[9]);
    }
}
