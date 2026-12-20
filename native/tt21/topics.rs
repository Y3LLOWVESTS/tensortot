use super::branch::Sample;
use std::collections::BTreeMap;
// A finite subject register survives intervening words. Entries are determined
// from teacher prompts and actual score gaps before evaluation.
type Key = (usize, usize, bool);
#[derive(Default)]
struct Counts {
    examples: usize,
    votes: BTreeMap<usize, f32>,
}
pub struct Topics {
    anchors: Vec<bool>,
    trusted: BTreeMap<Key, usize>,
    local: BTreeMap<Key, Vec<(usize, f32)>>,
    global: Vec<Vec<(usize, f32)>>,
}
impl Topics {
    pub fn fit(samples: &[Sample], v: &[&str]) -> Self {
        let mut anchors = vec![false; 32000];
        for noun in ["boy", "dog", "cat", "bird", "girl", "man", "fish", "friend"] {
            anchors[super::words(v, noun)[1]] = true;
        }
        let mut counts: BTreeMap<Key, Counts> = BTreeMap::new();
        let mut global: Vec<Counts> = (0..32000).map(|_| Counts::default()).collect();
        for s in samples {
            let p = &s.past;
            let a = p.iter().take(8).copied().find(|&t| anchors[t]).unwrap();
            let (&t, earlier) = p.split_last().unwrap();
            let record = counts.entry((a, t, earlier.contains(&t))).or_default();
            let total = &mut global[t];
            record.examples += 1;
            total.examples += 1;
            for &(id, gap) in &s.top {
                let mass = (-(gap as f32) / 256.).exp();
                *record.votes.entry(id).or_default() += mass;
                *total.votes.entry(id).or_default() += mass;
            }
        }
        fn compile(c: Counts) -> Vec<(usize, f32)> {
            let mut rows: Vec<_> = c
                .votes
                .into_iter()
                .map(|(id, n)| (id, (n / (c.examples as f32)).ln()))
                .collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            rows.truncate(64);
            rows
        }
        let local = counts
            .into_iter()
            .filter(|(_, c)| c.examples >= 4)
            .map(|(k, c)| (k, compile(c)))
            .collect();
        // Fit on 3/4 of streams and validate on the other 1/4. This
        // part uses neither evaluation labels nor counts from the other fit.
        let mut train = BTreeMap::<Key, Counts>::new();
        let mut validation = BTreeMap::<Key, Vec<usize>>::new();
        for s in samples {
            let (&t, e) = s.past.split_last().unwrap();
            let a = s
                .past
                .iter()
                .take(8)
                .copied()
                .find(|&id| anchors[id])
                .unwrap();
            let again = e.contains(&t);
            if (s.stream.wrapping_mul(173) % 512) < 128 {
                validation
                    .entry((a, t, again))
                    .or_default()
                    .push(s.top[0].0);
            } else {
                for subject in [0, a] {
                    let c = train.entry((subject, t, again)).or_default();
                    c.examples += 1;
                    for &(id, gap) in &s.top {
                        *c.votes.entry(id).or_default() += (-(gap as f32) / 256.).exp();
                    }
                }
            }
        }
        let winners: BTreeMap<_, _> = train
            .into_iter()
            .filter(|(_, c)| c.examples >= 8)
            .map(|(k, c)| (k, compile(c)[0].0))
            .collect();
        let mut trusted = BTreeMap::new();
        for (key, labels) in validation {
            let Some(&candidate) = winners.get(&key) else {
                continue;
            };
            let Some(&ordinary) = winners.get(&(0, key.1, key.2)) else {
                continue;
            };
            let hits = |t| labels.iter().filter(|&&id| id == t).count();
            if labels.len() >= 4
                && hits(candidate) * 2 >= labels.len()
                && hits(candidate) >= hits(ordinary) + 2
            {
                trusted.insert(key, candidate);
            }
        }
        println!("Independent subject rules {}", trusted.len());
        Self {
            anchors,
            local,
            global: global.into_iter().map(compile).collect(),
            trusted,
        }
    }
    pub fn remember(&self, anchor: &mut usize, t: usize, pos: usize) {
        if *anchor == 0 && pos < 8 && self.anchors[t] {
            *anchor = t;
        }
    }
    pub fn lookup(&self, anchor: usize, p: &[usize]) -> Option<usize> {
        let (&id, earlier) = p.split_last()?;
        self.trusted
            .get(&(anchor, id, earlier.contains(&id)))
            .copied()
    }
    pub fn entries(&self, anchor: usize, p: &[usize]) -> &[(usize, f32)] {
        let (&t, earlier) = p.split_last().unwrap();
        if anchor != 0 {
            if let Some(v) = self.local.get(&(anchor, t, earlier.contains(&t))) {
                return v;
            }
        }
        &self.global[t]
    }
}
