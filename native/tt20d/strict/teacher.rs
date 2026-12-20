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
    mode: usize,
    votes: Vec<Votes>,
    labels: Vec<usize>,
    short: Vec<[(u16, i16); 4]>,
}
pub struct Lessons {
    split: usize,
    small: usize,
    data: Vec<(Vec<usize>, usize)>,
    labels: Vec<usize>,
    pub tables: model::Address,
}
impl Lessons {
    pub fn collect(l: &mut Lab, v: &[&str], cases: &[Case]) -> Self {
        let mut data = Vec::new();
        let mut labels = Vec::new();
        let mut index = vec![usize::MAX; 32000];
        let mut starts = 0;
        team::set(true);
        let mut split = 0;
        let mut small = 0;
        for batch in 0..2 {
            let intros = if batch == 0 {
                ["One day a", "There was a", "A little", "One morning a"]
            } else {
                ["One night a", "One cold day a", "A happy", "One morning my"]
            };
            for intro in intros {
                for what in ["boy", "dog", "cat", "bird", "girl", "man", "fish", "friend"] {
                    let ends = if batch == 0 {
                        [
                            "went to",
                            "saw the",
                            "found the",
                            "sat on",
                            "was very",
                            "had a",
                            "went down",
                            "was in",
                        ]
                    } else {
                        [
                            "named",
                            "had a little",
                            "was in a big",
                            "and a little",
                            "was happy",
                            "sat under",
                            "went with",
                            "saw my",
                        ]
                    };
                    for end in ends {
                        let mut p = words(v, &format!("{intro} {what} {end}"));
                        assert!(cases.iter().all(|c| c.p != p), "TT20 training overlap");
                        starts += 1;
                        let mut kv = prefix(&l.dense, &p);
                        for _ in 0..64 {
                            if cases.iter().any(|c| p.starts_with(&c.p)) {
                                println!(
                                    "Teacher stopped before evaluation prefix at length {}",
                                    p.len()
                                );
                                break;
                            }
                            let x = l.exact(*p.last().unwrap(), &mut kv);
                            let gold = l.bound.pick(&x);
                            if index[gold] == usize::MAX {
                                index[gold] = labels.len();
                                labels.push(gold);
                            }
                            data.push((p.clone(), index[gold]));
                            if gold == 2 {
                                break;
                            }
                            p.push(gold);
                        }
                    }
                }
            }
            if batch == 0 {
                split = data.len();
                small = labels.len();
            }
        }
        let mut counts = vec![0usize; 32000];
        for (p, _) in &data[..split] {
            counts[*p.last().unwrap()] += 1;
        }
        assert!(data
            .iter()
            .all(|(p, _)| cases.iter().all(|c| !p.starts_with(&c.p))));
        let tables = l.dense.addresses(&counts);
        team::set(false);
        println!(
            "Teacher | {} decisions | {starts} starts | {} labels",
            data.len(),
            labels.len()
        );
        Lessons {
            split,
            small,
            data,
            labels,
            tables,
        }
    }
    pub fn train(&self, mode: usize) -> Branch {
        let expanded = mode >= 4;
        let mode = mode % 4;
        let labels = if expanded {
            self.labels.clone()
        } else {
            self.labels[..self.small].to_vec()
        };
        let n = if expanded {
            self.data.len()
        } else {
            self.split
        };
        let data: Vec<_> = self.data[..n]
            .iter()
            .map(|(p, g)| (addressed(p, &self.tables, mode), *g))
            .collect();
        assert!(labels.len() <= 2048);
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
        let short = votes
            .iter()
            .map(|v| std::array::from_fn(|i| (v.id[i], v.score[i])))
            .collect();
        Branch {
            mode,
            votes,
            labels,
            short,
        }
    }
}
impl Branch {
    pub fn vocabulary(&self) -> &[usize] {
        &self.labels
    }
    pub fn size(&self) -> usize {
        self.labels.len()
    }
}
fn addressed(p: &[usize], tables: &model::Address, mode: usize) -> Features {
    let mut f = features(p);
    if mode != 0 {
        let t = *p.last().unwrap();
        let ids = tables.locate(p, mode);
        for (i, id) in ids.into_iter().enumerate() {
            f[14 + i] = key(15 + i, t, id);
        }
    }
    f
}
impl Branch {
    pub fn fast<const SHORT: bool>(&self, p: &[usize], tables: &model::Address) -> (usize, i32) {
        use std::arch::x86_64::*;
        let mut y = [0i32; 2048];
        let f = addressed(p, tables, self.mode);
        for j in f {
            if SHORT {
                for &(k, s) in &self.short[j] {
                    y[k as usize] = y[k as usize].wrapping_add(s as i32);
                }
            } else {
                let v = &self.votes[j];
                for i in 0..K {
                    let k = v.id[i] as usize;
                    // At most 32*12 signed 16-bit votes fit comfortably in i32.
                    y[k] = y[k].wrapping_add(v.score[i] as i32);
                }
            }
        }
        let end = (self.labels.len() + 7) & !7;
        y[self.labels.len()..end].fill(i32::MIN);
        // Track the top two values per lane, including ties. The global
        // runner-up is either another lane maximum or this lane's second.
        let (first, second) = unsafe {
            let mut a = _mm256_set1_epi32(i32::MIN);
            let mut b = a;
            for part in y[..end].chunks_exact(8) {
                let x = _mm256_loadu_si256(part.as_ptr().cast());
                b = _mm256_max_epi32(b, _mm256_min_epi32(a, x));
                a = _mm256_max_epi32(a, x);
            }
            (
                std::mem::transmute::<__m256i, [i32; 8]>(a),
                std::mem::transmute::<__m256i, [i32; 8]>(b),
            )
        };
        let peak = first.into_iter().max().unwrap();
        let mut id = 0;
        for (j, part) in y[..end].chunks_exact(8).enumerate() {
            let mask = unsafe {
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                    _mm256_loadu_si256(part.as_ptr().cast()),
                    _mm256_set1_epi32(peak),
                )))
            };
            if mask != 0 {
                id = 8 * j + mask.trailing_zeros() as usize;
                break;
            }
        }
        let mut other = first;
        other[id % 8] = second[id % 8];
        (self.labels[id], peak - other.into_iter().max().unwrap())
    }
}
