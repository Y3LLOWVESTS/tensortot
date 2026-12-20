use super::*;
use std::collections::BTreeMap;
pub struct School {
    ranked: Vec<usize>,
    successors: Vec<Vec<usize>>,
}
impl School {
    pub fn new(cache: &Path, all: &[Case]) -> Self {
        let mut min = vec![u32::MAX; 32000];
        let mut freq = vec![0u32; 32000];
        let mut tables = vec![BTreeMap::<usize, u32>::new(); 32000];
        let text = fs::read_to_string(cache.join("teacher.tsv")).unwrap();
        let mut steps = 0;
        for line in text.lines() {
            let mut it = line.split('\t');
            let mut prefix: Vec<usize> = it
                .next()
                .unwrap()
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect();
            for row in it {
                assert!(all.iter().all(|c| !prefix.starts_with(&c.p)));
                let entries = &mut tables[*prefix.last().unwrap()];
                let mut first = None;
                for s in row.split(',') {
                    let (a, b) = s.split_once(':').unwrap_or((s, "0"));
                    let id = a.parse::<usize>().unwrap();
                    let gap = b.parse::<u32>().unwrap();
                    first.get_or_insert(id);
                    min[id] = min[id].min(gap);
                    freq[id] += 1;
                    let best = entries.entry(id).or_insert(gap);
                    *best = (*best).min(gap);
                }
                prefix.push(first.unwrap());
                steps += 1;
            }
        }
        assert_eq!(steps, 32705);
        let mut ranked: Vec<_> = (0..32000).filter(|&id| freq[id] > 0).collect();
        ranked.sort_unstable_by_key(|&id| (min[id], std::cmp::Reverse(freq[id]), id));
        let successors = tables
            .into_iter()
            .map(|table| {
                let mut ids: Vec<_> = table.into_iter().collect();
                ids.sort_unstable_by_key(|&(id, g)| (g, id));
                ids.into_iter().map(|v| v.0).collect()
            })
            .collect();
        println!("{} distinct teacher candidates", ranked.len());
        Self { ranked, successors }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Simd,
    Base,
    Next,
    Reserve,
    All,
}
use Mode::*;
const METHODS: [Mode; 7] = [Dense, TeamDense, Simd, Base, Next, Reserve, All];
struct Lab21<'a> {
    head: &'a Head,
    plan: model::Plan,
    bands: head::Bands,
    tables: Vec<head::Roster>,
    // The extra rows are stored once per last ID and shared across starts.
    extra: Vec<Vec<Vec<usize>>>,
}
impl Lab21<'_> {
    fn trial(&mut self, l: &mut Lab, c: &Case, m: Mode) -> (Vec<usize>, u128, u128, u128, usize) {
        let started = Instant::now();
        team::set(m != Dense);
        let mut kv = Cache::new();
        let mut inputs = c.p.clone();
        inputs.reserve(c.limit + 64);
        let mut visited = 0;
        let mut projection = 0;
        let mut body = 0;
        let mut id = c.p[0];
        for pos in 0..c.p.len() + c.limit - 1 {
            let step = Instant::now();
            let state = match m {
                Dense => l.dense.step(id, &mut kv),
                TeamDense => l.exact(id, &mut kv),
                _ => l.panels.step15::<4, false>(
                    id,
                    &mut kv,
                    &l.first,
                    &l.tiles,
                    &self.plan,
                    &mut [0; 6],
                ),
            };
            body += step.elapsed().as_nanos();
            if pos + 1 < c.p.len() {
                id = c.p[pos + 1];
                continue;
            }
            let step = Instant::now();
            id = match m {
                Dense => l.h.pick(&state),
                TeamDense => l.bound.pick(&state),
                Simd => self
                    .bands
                    .pick::<true, false>(&mut l.bound, self.head, &l.h, &state),
                _ => {
                    let j = match m {
                        Base | Next => 0,
                        Reserve => 1,
                        All => 2,
                        _ => unreachable!(),
                    };
                    let n = inputs.len();
                    if m == Next || m == Reserve {
                        inputs.extend_from_slice(&self.extra[j][id]);
                    }
                    assert!(inputs.len() <= 128);
                    let (t, _, rows) = self.tables[j].peek(self.head, &l.h, &state, &inputs);
                    visited += rows;
                    inputs.truncate(n);
                    t
                }
            };
            projection += step.elapsed().as_nanos();
            inputs.push(id);
            if id == 2 {
                break;
            }
        }
        team::set(false);
        inputs.drain(..c.p.len());
        (
            inputs,
            started.elapsed().as_nanos(),
            body,
            projection,
            visited,
        )
    }
}
pub fn run(l: &mut Lab, head: &Head, all: &[Case], learned: &School, out: &Path) {
    let mut tables = Vec::new();
    let mut extra = Vec::new();
    for n in [992, 2048, learned.ranked.len()] {
        let table = head::Roster::new(head, &l.h, &l.fit.order, &learned.ranked[..n]);
        extra.push(
            learned
                .successors
                .iter()
                .map(|ids| {
                    ids.iter()
                        .copied()
                        .filter(|&id| !table.contains(head, id))
                        .take(64)
                        .collect()
                })
                .collect(),
        );
        tables.push(table);
    }
    let mut engine = Lab21 {
        head,
        tables,
        extra,
        plan: model::Plan::new(&l.dense),
        bands: head::Bands::new(&l.bound),
    };
    let mut summary=String::from("group\tcase\tmode\tpass\toutputs\tns\tbody_ns\thead_ns\trows\tmatch\tfirst\tmissing\tdecisions\n");
    let mut raw = String::new();
    for (i, c) in all
        .iter()
        .enumerate()
        .filter(|(i, c)| *i < 3 || c.set != "other")
    {
        let group = if i < 3 { "probe" } else { c.set };
        let c = Case {
            label: c.label.clone(),
            p: c.p.clone(),
            limit: c.limit.min(if group == "test" { 48 } else { 32 }),
            set: group,
        };
        let mut previous = Vec::new();
        for pass in 0..2 {
            let n = METHODS.len();
            let mut results = vec![(Vec::new(), 0, 0, 0, 0); n];
            for k in 0..n {
                let slot = (i + if pass == 0 { k } else { n - 1 - k }) % n;
                results[slot] = engine.trial(l, &c, METHODS[slot]);
            }
            let gold = &results[0].0;
            assert_eq!(gold, &results[1].0);
            assert_eq!(gold, &results[2].0);
            for (j, (ids, time, body, head_ns, rows)) in results.iter().enumerate() {
                let m = METHODS[j];
                if pass == 0 {
                    previous.push(ids.clone());
                    writeln!(raw, "{}\t{m:?}\t{:?}\t{}\t{ids:?}", c.label, c.p, c.limit).unwrap();
                } else {
                    assert_eq!(&previous[j], ids);
                }
                let same = ids == gold;
                let first = if same {
                    0
                } else {
                    1 + ids.iter().zip(gold).take_while(|(a, b)| a == b).count()
                };
                let mut missing = 0;
                if j >= 3 {
                    let bank = match m {
                        Base | Next => 0,
                        Reserve => 1,
                        All => 2,
                        _ => unreachable!(),
                    };
                    let mut p = c.p.clone();
                    let mut absent = 0;
                    for (idx, &target) in gold.iter().enumerate() {
                        if !engine.tables[bank].contains(head, target)
                            && !p.contains(&target)
                            && (!(m == Next || m == Reserve)
                                || !engine.extra[bank][*p.last().unwrap()].contains(&target))
                        {
                            missing += 1;
                            if absent == 0 {
                                absent = idx + 1;
                            }
                        }
                        p.push(target);
                    }
                    assert_eq!(first, absent);
                }
                let outputs = ids.len() - usize::from(ids.last() == Some(&2));
                writeln!(summary,"{group}\t{}\t{m:?}\t{pass}\t{outputs}\t{time}\t{body}\t{head_ns}\t{rows}\t{}\t{first}\t{missing}\t{}",c.label,usize::from(same),gold.len()).unwrap();
            }
        }
    }
    fs::write(out.join("trials.tsv"), summary).unwrap();
    fs::write(out.join("output.ids"), raw).unwrap();
}
