// Train only on fixed calibration starts. No test trajectories enter this bank.
use super::*;
const K: usize = 48;
type Key = [i16; K];
const CAL: &[&str] = &[
    "The sun was hot",
    "A man had a small",
    "It was time to go",
    "My friend and I",
    "There was a big red",
    "The cat was very",
    "The dog was little",
    "The man went to the",
    "One day a little",
    "It was a cold",
    "My little cat had",
    "A big dog was",
    "The water was very",
    "One night a man",
    "There was a little",
    "The sun went to",
];
struct Entry {
    ids: Vec<usize>,
    keys: Vec<Key>,
}
pub struct Bank {
    rows: Vec<paths::Path>,
    by_token: Vec<Vec<(usize, usize)>>,
    examples: Vec<Entry>,
    pub hot: Vec<usize>,
    pub count: usize,
    pub bridge: bridge::Bridge,
    pub early: bridge::Bridge,
}
fn fingerprint(x: &State, rows: &[paths::Path]) -> Key {
    // Floating state is converted once at the model boundary.
    let peak = x.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-20);
    let codes = x.map(|v| (v * (127. / peak)).round() as i16);
    let raw: [i64; K] = std::array::from_fn(|k| {
        rows[k]
            .iter()
            .zip(codes)
            .map(|(&w, q)| i64::from(w) * i64::from(q))
            .sum()
    });
    let scale = raw.iter().map(|v| v.abs()).max().unwrap().max(1);
    raw.map(|v| ((v * 1023) / scale) as i16)
}
impl Bank {
    pub fn fit(
        d: &Fused,
        scout: &Fused,
        h: &mut Packed,
        v: &[&str],
        tests: &[(&str, Vec<usize>)],
    ) -> Self {
        let rows: Vec<_> = (0..2).flat_map(|side| paths::bank("orbit", side)).collect();
        let mut counts = vec![0u32; h.scores.len()];
        let mut examples = vec![];
        let mut by_token = vec![vec![]; model::VOC];
        let mut count = 0;
        let mut fit = bridge::Fit::new();
        let mut early = bridge::Fit::new();
        let empty = model::Table::new(d, &[]);
        for &text in CAL {
            let mut ids = words(v, text);
            assert!(!tests.iter().any(|(_, p)| p == &ids));
            let mut kv = prefix(d, &ids);
            let mut fast = prefix(d, &ids);
            let mut earlykv = prefix(d, &ids);
            let mut keys = vec![[0; K]; ids.len()];
            for _ in 0..64 {
                let state = d.step(*ids.last().unwrap(), &mut kv);
                let one = scout.step_mode::<3>(*ids.last().unwrap(), &mut fast);
                fit.add(&one, &state);
                early.add(
                    &d.cached::<true>(*ids.last().unwrap(), &mut earlykv, &empty),
                    &state,
                );
                let id = h.pick(&state);
                let mut order: Vec<_> = (0..counts.len()).collect();
                order.select_nth_unstable_by(64, |&a, &b| {
                    h.scores[b].total_cmp(&h.scores[a]).then(a.cmp(&b))
                });
                for &j in &order[..64] {
                    counts[j] += 1;
                }
                if id == 2 {
                    break;
                }
                keys.push(fingerprint(&state, &rows));
                by_token[id].push((examples.len(), ids.len()));
                ids.push(id);
                count += 1;
            }
            examples.push(Entry { ids, keys });
        }
        let mut hot: Vec<_> = (0..counts.len()).collect();
        hot.sort_unstable_by_key(|&i| (std::cmp::Reverse(counts[i]), i));
        hot.truncate(1024);
        hot.sort_unstable();
        Self {
            rows,
            by_token,
            examples,
            hot,
            count,
            bridge: fit.finish(),
            early: early.finish(),
        }
    }
    // A longer exact suffix wins. Opposite-wave features only break ties among
    // earlier calibration contexts with the same suffix. No test answers are cached.
    pub fn propose(
        &self,
        p: &[usize],
        prior: Option<&State>,
        field: bool,
        cap: usize,
    ) -> Vec<usize> {
        let last = *p.last().unwrap();
        let mut top = 0;
        let mut ties = vec![];
        for &(i, j) in &self.by_token[last] {
            let ids = &self.examples[i].ids;
            if j + 1 == ids.len() {
                continue;
            }
            let n = p
                .iter()
                .rev()
                .zip(ids[..=j].iter().rev())
                .take(10)
                .take_while(|(a, b)| a == b)
                .count();
            if n > top {
                top = n;
                ties.clear();
            }
            if n == top {
                ties.push((i, j));
            }
        }
        if top < 2 || ties.is_empty() {
            return vec![];
        }
        let mut best = ties[0];
        if field && ties.len() > 1 {
            if let Some(x) = prior {
                let key = fingerprint(x, &self.rows);
                best = *ties
                    .iter()
                    .min_by_key(|&&(i, j)| {
                        self.examples[i].keys[j]
                            .iter()
                            .zip(key)
                            .map(|(&a, b)| i64::from(a - b).pow(2))
                            .sum::<i64>()
                    })
                    .unwrap();
            }
        }
        let (i, j) = best;
        let source = &self.examples[i].ids[j + 1..];
        // Require multiple matching continuations on two-token contexts.
        let support = ties
            .iter()
            .filter(|&&(i, j)| self.examples[i].ids[j + 1] == source[0])
            .count();
        if top == 2 && (support < 2 || support * 3 < ties.len() * 2) {
            return vec![];
        }
        source
            .iter()
            .copied()
            .take(cap.min(if top >= 4 { 7 } else { 3 }))
            .collect()
    }
}
