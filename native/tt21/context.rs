use super::branch::Sample;
use std::collections::BTreeMap;
const W: usize = 8;
#[derive(Default)]
struct Build {
    edges: BTreeMap<usize, usize>,
    counts: BTreeMap<usize, u64>,
    hits: u64,
    back: usize,
    depth: usize,
}
#[derive(Default)]
struct Node {
    back: usize,
    edges: Vec<(usize, usize)>,
    choices: Vec<(usize, u32)>,
    depth: usize,
}
pub struct Memory {
    nodes: Vec<Node>,
}
impl Memory {
    pub fn fit(samples: &[Sample]) -> Self {
        let mut build = vec![Build::default()];
        // Reserve a node even when a prefix occurs only in a training prompt.
        for s in samples {
            let mass: [u64; 16] = s
                .top
                .map(|(_, gap)| 8_388_608 / (256 + gap as u64).pow(2).max(1));
            for len in 0..=W.min(s.past.len()) {
                let mut node = 0;
                for &tok in &s.past[s.past.len() - len..] {
                    node = match build[node].edges.get(&tok) {
                        Some(&id) => id,
                        None => {
                            let id = build.len();
                            let depth = build[node].depth + 1;
                            build[node].edges.insert(tok, id);
                            build.push(Build {
                                depth,
                                ..Build::default()
                            });
                            id
                        }
                    };
                }
                build[node].hits += 1;
                for (&(tok, _), v) in s.top.iter().zip(mass) {
                    if v != 0 {
                        *build[node].counts.entry(tok).or_default() += v;
                    }
                }
            }
        }
        let mut nodes: Vec<Node> = build
            .iter()
            .map(|b| Node {
                edges: b.edges.iter().map(|(&tok, &id)| (tok, id)).collect(),
                depth: b.depth,
                ..Node::default()
            })
            .collect();
        let mut queue = vec![0];
        let mut cursor = 0;
        while cursor < queue.len() {
            let i = queue[cursor];
            cursor += 1;
            for &(tok, child) in &nodes[i].edges {
                let mut f = build[i].back;
                if i != 0 {
                    while f != 0 && !build[f].edges.contains_key(&tok) {
                        f = build[f].back;
                    }
                    build[child].back = build[f].edges.get(&tok).copied().unwrap_or(0);
                }
                queue.push(child);
            }
            let b = &build[i];
            let mut sum: BTreeMap<usize, u64> =
                b.counts.iter().map(|(&id, &n)| (id, n * 4096)).collect();
            if i != 0 {
                for &(id, score) in &nodes[b.back].choices {
                    *sum.entry(id).or_default() += score as u64 * 96;
                }
            }
            let total: u64 = sum.values().sum();
            let mut choices: Vec<_> = sum
                .into_iter()
                .map(|(id, n)| (id, (n * 4096 / total) as u32))
                .collect();
            choices.sort_unstable_by_key(|&(id, n)| (std::cmp::Reverse(n), id));
            choices.truncate(16);
            nodes[i].choices = choices;
            nodes[i].back = b.back;
            assert!(i == 0 || nodes[b.back].depth < nodes[i].depth);
        }
        assert_eq!(queue.len(), nodes.len());
        println!("Suffix states {}", nodes.len());
        Self { nodes }
    }
    pub fn update(&self, mut i: usize, t: usize) -> usize {
        loop {
            let node = &self.nodes[i];
            if let Ok(j) = node.edges.binary_search_by_key(&t, |p| p.0) {
                return node.edges[j].1;
            }
            if i == 0 {
                return 0;
            }
            i = node.back;
        }
    }
    pub fn scores(&self, mut i: usize, len: usize) -> &[(usize, u32)] {
        while self.nodes[i].depth > len {
            i = self.nodes[i].back;
        }
        &self.nodes[i].choices
    }
}
