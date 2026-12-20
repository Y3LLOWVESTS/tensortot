use super::*;
use std::collections::BTreeMap;
#[derive(Default)]
pub struct Memory {
    suffix: BTreeMap<Vec<usize>, BTreeMap<usize, u32>>,
    by_token: BTreeMap<usize, Vec<(State, usize)>>,
}
impl Memory {
    pub fn add(&mut self, h: &[usize], z: State, y: usize) {
        self.by_token
            .entry(*h.last().unwrap())
            .or_default()
            .push((z, y));
        for n in 2..=h.len().min(8) {
            *self
                .suffix
                .entry(h[h.len() - n..].to_vec())
                .or_default()
                .entry(y)
                .or_default() += 1;
        }
    }
    pub fn pick(&self, h: &[usize], z: &State, rank: &head::Direct) -> usize {
        let mut s = rank.scores(z);
        let mut extra = BTreeMap::new();
        let mut boost = |id: usize, b: f32| match rank.tokens().binary_search(&id) {
            Ok(j) => s[j] += b,
            Err(_) => *extra.entry(id).or_insert(0f32) += b,
        };
        if let Some(rows) = self.by_token.get(h.last().unwrap()) {
            let mut near = [(f32::INFINITY, 0); 4];
            for (a, id) in rows {
                let mut d = [0.; 8];
                for (x, y) in a.chunks_exact(8).zip(z.chunks_exact(8)) {
                    for k in 0..8 {
                        let u = x[k] - y[k];
                        d[k] += u * u;
                    }
                }
                let dist = d.iter().sum::<f32>();
                if dist < near[3].0 {
                    near[3] = (dist, *id);
                    for j in (1..4).rev() {
                        if near[j].0 < near[j - 1].0 {
                            near.swap(j - 1, j);
                        }
                    }
                }
            }
            for (j, (d, id)) in near.into_iter().enumerate() {
                if d.is_finite() {
                    boost(id, 1.5 / (1 + j) as f32);
                }
            }
        }
        for n in (2..=h.len().min(8)).rev() {
            if let Some(row) = self.suffix.get(&h[h.len() - n..]) {
                let total = row.values().sum::<u32>() as f32;
                for (&id, &v) in row {
                    boost(id, (n as f32 - 1.) * v as f32 / (total + 1.));
                }
                break;
            }
        }
        let j = best(&s);
        if let Some((id, b)) = extra.into_iter().max_by(|x, y| x.1.total_cmp(&y.1)) {
            if b >= 3. {
                return id;
            }
        }
        rank.tokens()[j]
    }
}
