use super::*;
use std::collections::BTreeMap;
const B: usize = 65536;
const DIM: usize = 32;
const K: usize = 12;
type Features = [usize; DIM];
fn key(a: usize, b: usize, c: usize) -> usize {
    let x = ((a as u64) << 42) ^ ((b as u64) << 21) ^ c as u64;
    (x.wrapping_mul(0x9e3779b97f4a7c15) >> 48) as usize
}
fn features(p: &[usize]) -> Features {
    let n = p.len();
    let lag = |i: usize| if i < n { p[n - 1 - i] } else { 32000 };
    let t = lag(0);
    let mut r = [0; DIM];
    let mut h = 0u64;
    for j in 0..7 {
        let w = lag(j);
        h = h.wrapping_mul(1000003).wrapping_add(w as u64 + 1);
        r[j] = key(j + 1, (h >> 21) as usize, h as usize & 0x1fffff);
        r[j + 7] = key(j + 8, w, 0);
        r[j + 14] = key(j + 15, t, lag(j + 2));
    }
    let mut seen = 0;
    let mut best = 0;
    let mut next = 32000;
    for end in (1..n).rev() {
        if p[end - 1] != t {
            continue;
        }
        seen += 1;
        let mut z = 1;
        while z < end.min(12) && p[end - 1 - z] == lag(z) {
            z += 1;
        }
        if z > best {
            best = z;
            next = p[end];
        }
    }
    for j in 0..5 {
        r[21 + j] = key(22 + j, t, p.get(j + 1).copied().unwrap_or(32000));
    }
    r[26] = key(27, t, seen.min(4));
    r[27] = key(28, next, best.min(4));
    r[28] = key(29, next, t);
    r[29] = key(30, t, n.min(40) / 5);
    r[30] = key(31, t, lag(1));
    r[31] = key(32, lag(1), lag(2));
    r
}
#[derive(Clone, Copy, Default)]
struct Votes {
    id: [u16; K],
    score: [i16; K],
}
pub struct Branch {
    votes: Vec<Votes>,
    labels: Vec<usize>,
}
impl Branch {
    pub fn train(l: &mut Lab, v: &[&str], cases: &[Case]) -> Self {
        let mut data = Vec::new();
        let mut labels = Vec::new();
        let mut index = vec![usize::MAX; 32000];
        let mut starts = 0;
        team::set(true);
        for intro in ["One day a", "There was a", "A little", "One morning a"] {
            for what in ["boy", "dog", "cat", "bird", "girl", "man", "fish", "friend"] {
                for end in [
                    "went to",
                    "saw the",
                    "found the",
                    "sat on",
                    "was very",
                    "had a",
                    "went down",
                    "was in",
                ] {
                    let mut p = words(v, &format!("{intro} {what} {end}"));
                    assert!(cases.iter().all(|c| c.p != p), "TT19 training overlap");
                    starts += 1;
                    let mut kv = prefix(&l.dense, &p);
                    for _ in 0..64 {
                        let x = l.exact(*p.last().unwrap(), &mut kv);
                        let gold = l.bound.pick(&x);
                        if index[gold] == usize::MAX {
                            index[gold] = labels.len();
                            labels.push(gold);
                        }
                        data.push((features(&p), index[gold]));
                        if gold == 2 {
                            break;
                        }
                        p.push(gold);
                    }
                }
            }
        }
        team::set(false);
        assert!(labels.len() <= 1024);
        // Averaged multiclass margin updates. Unobserved output features cost
        // no space during fitting. Compilation keeps K largest signed votes.
        let mut weights = vec![BTreeMap::<usize, (i32, i64)>::new(); B];
        let mut y = vec![0i32; labels.len()];
        for pass in 0..6 {
            for step in 0..data.len() {
                let (f, gold) = &data[(step + pass * 2137) % data.len()];
                y.fill(0);
                for &j in f {
                    for (&id, &(w, _)) in &weights[j] {
                        y[id] += w;
                    }
                }
                let good = y[*gold];
                y[*gold] = i32::MIN;
                let mut alt = 0;
                for j in 1..y.len() {
                    if y[j] > y[alt] {
                        alt = j;
                    }
                }
                let delta = ((y[alt] + 256 - good + 63) / 64).clamp(0, 8);
                if delta > 0 {
                    for &j in f {
                        for (id, d) in [(*gold, delta), (alt, -delta)] {
                            let (w, avg) = weights[j].entry(id).or_default();
                            *w += d;
                            *avg +=
                                i64::from(d) * (6 * data.len() - pass * data.len() - step) as i64;
                        }
                    }
                }
            }
        }
        let votes: Vec<_> = weights
            .into_iter()
            .map(|m| {
                let mut a: Vec<_> = m.into_iter().collect();
                a.sort_by_key(|&(_, (_, w))| std::cmp::Reverse(w.abs()));
                let mut v = Votes::default();
                for (i, (id, (_, w))) in a.into_iter().take(K).enumerate() {
                    v.id[i] = id as u16;
                    v.score[i] = i16::try_from(w * 16 / (6 * data.len()) as i64).unwrap();
                }
                v
            })
            .collect();
        println!(
            "Branch | {} steps from {starts} starts | {} labels | {} bytes of votes",
            data.len(),
            labels.len(),
            std::mem::size_of_val(&votes[..])
        );
        Self { votes, labels }
    }
    pub fn size(&self) -> usize {
        self.labels.len()
    }
    pub fn pick(&self, p: &[usize]) -> (usize, i32) {
        let mut y = [0i32; 1024];
        let f = features(p);
        for j in f {
            let v = &self.votes[j];
            for i in 0..K {
                y[v.id[i] as usize] += i32::from(v.score[i]);
            }
        }
        let max = |y: &[i32; 1024]| {
            let mut lane = [i32::MIN; 8];
            for row in y.chunks_exact(8) {
                for j in 0..8 {
                    lane[j] = lane[j].max(row[j]);
                }
            }
            lane.into_iter().max().unwrap()
        };
        y[self.labels.len()..].fill(i32::MIN);
        let peak = max(&y);
        let id = y.iter().position(|&v| v == peak).unwrap();
        y[id] = i32::MIN;
        (self.labels[id], peak - max(&y))
    }
}
