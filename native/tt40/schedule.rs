// Development only. Select once from temporally mirrored, paired samples.
// Every component has an unchanged Three option.
use std::{fmt::Write as _, hint::black_box, time::Instant};
pub struct Bench {
    samples: [[Vec<u128>; 3]; 2],
}
impl Bench {
    pub fn new() -> Self {
        Self {
            samples: Default::default(),
        }
    }
    pub fn add(&mut self, pass: usize, mode: usize, ns: u128) {
        self.samples[pass][mode].push(ns)
    }
    pub fn choose(&mut self, log: &mut String, name: &str, labels: &[&str]) -> usize {
        let mut totals = [[0u128; 2]; 3];
        let mut med = [[0u128; 2]; 3];
        let n = self.samples[0][0].len();
        assert!(n > 0);
        for (pass, rows) in self.samples.iter_mut().enumerate() {
            for m in 0..labels.len() {
                let a = &mut rows[m];
                assert_eq!(a.len(), n);
                a.sort_unstable();
                totals[m][pass] = a.iter().sum();
                med[m][pass] = (a[(n - 1) / 2] + a[n / 2]) / 2;
            }
        }
        let best = (1..labels.len())
            .filter(|&m| {
                (0..2).all(|p| {
                    totals[m][p] * 100 <= totals[0][p] * 97 && med[m][p] * 100 <= med[0][p] * 97
                })
            })
            .min_by_key(|&m| totals[m].iter().sum::<u128>())
            .unwrap_or(0);
        for (i, label) in labels.iter().enumerate() {
            writeln!(
                log,
                "{name}\t{label}\t{n}\t{}\t{}\t{}\t{}\t{}",
                totals[i][0],
                totals[i][1],
                med[i][0],
                med[i][1],
                i == best
            )
            .unwrap();
        }
        best
    }
}
pub fn order40(i: usize, slot: usize, n: usize, pass: usize) -> usize {
    (i + if pass == 0 { slot } else { n - 1 - slot }) % n
}
impl Fused<'_> {
    pub fn tune40(&self, first: &First, training: &[Vec<usize>], log: &mut String) -> Plan {
        let mut sets: [Vec<(State, State, State)>; L] = Default::default();
        let mut ctx: [Bench; 2] = std::array::from_fn(|_| Bench::new());
        // Each sequence has its own fresh cache. Compare the complete layer-zero
        // input lookup, rotation, writes and attention on both sides of t=15.
        for pass in 0..2 {
            let mut live = [Live::new(), Live::new()];
            let seq = &training[0];
            for (t, &id) in seq.iter().take(48).enumerate() {
                let mut result = [[0.; D]; 2];
                for slot in 0..2 {
                    let m = order40(t, slot, 2, pass);
                    let active = m == 1;
                    let st = Instant::now();
                    let mut f = Frame::empty();
                    f.project(self, first, id, t, 0, active);
                    f.publish(&mut live[m], first, id, t, 0, active);
                    result[m] = black_box(attention40(&f.q, &live[m], first, 0, t, active));
                    let ns = st.elapsed().as_nanos();
                    live[m].kv.pos = t + 1;
                    ctx[usize::from(t >= 15)].add(pass, m, ns)
                }
                close40(&result[0], &result[1], "value reference", 0, t);
                close40(&live[0].kv.key[t], &live[1].kv.key[t], "layer 0 K", 0, t);
                close40(
                    &live[0].kv.value[t],
                    resolve(first, &live[1].tags, &live[1].kv, t)
                        .try_into()
                        .unwrap(),
                    "layer 0 V",
                    0,
                    t,
                );
            }
        }
        let short = ctx[0].choose(log, "layer0_short", &["copy", "reference"]);
        let long = if training[0].len() > 15 {
            ctx[1].choose(log, "layer0_long", &["copy", "reference"])
        } else {
            0
        };
        let mut plan = Plan {
            tags: short == 1 && long == 1,
            ..Default::default()
        };
        for seq in training.iter().take(4) {
            let mut v = Live::new();
            for (t, &id) in seq.iter().take(12).enumerate() {
                let mut f = Frame::empty();
                for (l, layer) in self.0.layers.iter().enumerate() {
                    f.project(self, first, id, t, l, false);
                    f.publish(&mut v, first, id, t, l, false);
                    f.attend(layer, &v, first, l, t, false);
                    let x = f.x;
                    let u = norm(&x, &layer.fnorm);
                    ff_control(layer, &u, &mut f.x);
                    if t % 2 == 1 {
                        sets[l].push((x, u, f.x));
                        if t == 1 {
                            prepared_check(layer, &u)
                        }
                    }
                }
                v.kv.pos = t + 1
            }
        }
        for (l, layer) in self.0.layers.iter().enumerate() {
            let mut b = Bench::new();
            let n = sets[l].len();
            for pass in 0..2 {
                for r in 0..n {
                    let i = if pass == 0 { r } else { n - 1 - r };
                    let (start, u, gold) = &sets[l][i];
                    for slot in 0..3 {
                        let k = order40(i, slot, 3, pass);
                        let mut x = *start;
                        let timer = Instant::now();
                        routed(k as u8, layer, black_box(u), &mut x);
                        black_box(&x);
                        b.add(pass, k, timer.elapsed().as_nanos());
                        close40(gold, &x, "down residual", l, i);
                    }
                }
            }
            plan.layers[l] =
                b.choose(log, &format!("ffn_{l}"), &["three", "relay", "coupled"]) as u8;
        }
        // Compare causally batched and ordered prefill on the same schedule.
        let mut pre = Bench::new();
        for pass in 0..2 {
            for k in 0..8 {
                let i = if pass == 0 { k } else { 7 - k };
                let seq = &training[i];
                let n = seq.len().min([8, 13, 17, 24][i % 4]);
                let mut live = [Live::new(), Live::new()];
                for slot in 0..2 {
                    let m = order40(i, slot, 2, pass);
                    let p = Plan {
                        prefill: m == 1,
                        ..plan
                    };
                    let start = Instant::now();
                    self.start40(&seq[..n], &mut live[m], first, &p);
                    black_box(&live[m]);
                    pre.add(pass, m, start.elapsed().as_nanos())
                }
                for j in 0..n {
                    for l in 0..L {
                        let r = l * MAX + j;
                        close40(&live[0].kv.key[r], &live[1].kv.key[r], "prefill K", l, j);
                        close40(
                            &live[0].kv.value[r],
                            &live[1].kv.value[r],
                            "prefill V",
                            l,
                            j,
                        )
                    }
                    assert_eq!(live[0].tags[j], live[1].tags[j]);
                }
            }
        }
        plan.prefill = pre.choose(log, "prefix", &["ordered", "causal"]) == 1;
        plan
    }
}
