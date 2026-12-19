use super::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Dense,
    TeamDense,
    TeamFine,
    Rapid,
    Larger,
    Rank,
    Fold,
    Select,
    TwinRapid,
    TwinRank,
    Route,
    Bigram,
}
pub use Mode::*;
pub const MODES: [Mode; 12] = [
    Dense, TeamDense, TeamFine, Rapid, Larger, Rank, Fold, Select, TwinRapid, TwinRank, Route,
    Bigram,
];
#[derive(Default)]
pub struct Trial {
    pub ids: Vec<usize>,
    pub ns: u128,
    pub proposed: usize,
    pub accepted: usize,
    pub single: usize,
    pub rounds: usize,
}
impl Trial {
    pub fn count(&self) -> usize {
        self.ids.len() - (self.ids.last() == Some(&2)) as usize
    }
}
pub fn decode(
    l: &mut Lab,
    s: &distill::Student,
    c: &Case,
    pre: Option<&Cache>,
    mode: Mode,
) -> Trial {
    let mut warm = pre.map(Cache::fork);
    let mut r = Trial {
        ids: Vec::with_capacity(c.limit),
        ..Trial::default()
    };
    let start = Instant::now();
    team::set(mode != Dense);
    let mut kv = warm.take().unwrap_or_else(Cache::new);
    if pre.is_none() {
        for &t in &c.p[..c.p.len() - 1] {
            match mode {
                Fold => {
                    l.panels.context(t, &mut kv, &s.folded.first, &l.tiles);
                }
                Rapid | Rank | Larger => {
                    l.early(t, &mut kv);
                }
                TeamFine => {
                    l.fine(t, &mut kv);
                }
                Dense => {
                    l.dense.step(t, &mut kv);
                }
                _ => {
                    l.exact(t, &mut kv);
                }
            }
        }
    }
    let mut t = *c.p.last().unwrap();
    while r.ids.len() < c.limit {
        r.rounds += 1;
        let p = kv.position();
        assert_eq!(p, c.p.len() - 1 + r.ids.len());
        let id = match mode {
            Fold => s.folded.pick(l, t, &mut kv).0,
            Dense => l.h.pick(&l.dense.step(t, &mut kv)),
            TeamDense => {
                let y = l.exact(t, &mut kv);
                l.bound.pick(&y)
            }
            TeamFine => {
                let y = l.fine(t, &mut kv);
                l.bound.pick(&y)
            }
            Rapid | Larger | Rank => {
                let z = l.early(t, &mut kv);
                match mode {
                    Rapid => l.direct.pick(&z),
                    Larger => s.larger.pick(&z),
                    _ => s.rank.pick(&z),
                }
            }
            TwinRapid | TwinRank | Route | Bigram | Select => {
                let guess = if r.ids.len() + 1 >= c.limit {
                    None
                } else if mode == Select {
                    let (a, gap) = s.folded.pick(l, t, &mut kv);
                    kv.rewind(p);
                    (gap >= 2.5).then_some(a)
                } else if mode == Bigram {
                    let (a, h, n) = s.freq[t];
                    (n >= 4 && h * 4 >= 3 * n).then_some(a)
                } else {
                    // Only the pending position was written. Dense verification overwrites it.
                    let z = l.early(t, &mut kv);
                    kv.rewind(p);
                    let (a, gap) = distill::choice(
                        if mode == TwinRapid {
                            &l.direct
                        } else {
                            &s.rank
                        },
                        &z,
                    );
                    (mode != Route || gap >= 2.5).then_some(a)
                };
                if let Some(a) = guess.filter(|&a| a != 2) {
                    r.proposed += 1;
                    let y = l.dense.twin([t, a], &mut kv, &l.tiles);
                    let first = l.bound.pick(&y[0]);
                    if first == a {
                        r.accepted += 1;
                        r.ids.push(first);
                        l.bound.pick(&y[1])
                    } else {
                        kv.rewind(p + 1);
                        first
                    }
                } else {
                    r.single += 1;
                    let y = l.exact(t, &mut kv);
                    l.bound.pick(&y)
                }
            }
        };
        r.ids.push(id);
        t = id;
        if id == 2 {
            break;
        }
    }
    team::set(false);
    r.ns = start.elapsed().as_nanos();
    assert_eq!(r.rounds + r.accepted, r.ids.len());
    r
}
// Diagnostic lower cost under perfect free proposals. This is excluded from live rates.
pub fn perfect(l: &mut Lab, c: &Case, pre: &Cache, ids: &[usize]) -> u128 {
    let mut kv = pre.fork();
    let mut t = *c.p.last().unwrap();
    let start = Instant::now();
    team::set(true);
    for a in ids.chunks(2) {
        if a.len() == 2 {
            let y = l.dense.twin([t, a[0]], &mut kv, &l.tiles);
            assert_eq!(l.bound.pick(&y[0]), a[0]);
            t = l.bound.pick(&y[1]);
            assert_eq!(t, a[1]);
        } else {
            let y = l.exact(t, &mut kv);
            assert_eq!(l.bound.pick(&y), a[0]);
        }
    }
    team::set(false);
    start.elapsed().as_nanos()
}
