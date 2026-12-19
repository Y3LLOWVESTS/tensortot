use super::*;
// All paths process their own prompt. The timer includes allocation and every prompt step.
pub(super) fn run(lab: &mut Lab, v: &[&str], out: &Path, known: &[Case]) {
    let tests = [
        "The old dog went to the river with my father",
        "A little boy saw a white boat in the water",
        "One night my friend found a black cat",
        "The fish was under the little green boat",
        "My father had a red ball and a small dog",
        "The wind was cold and the sun went down",
        "I saw a little bird at the door",
        "One morning the girl and her dog went to the beach",
    ];
    let modes = [TeamDense, TeamFine, Front, GuardRapid];
    let mut log = String::from("case\tmode\tprompt_len\temitted\tns\tmatch\tfirst_1based\n");
    let mut good = [0; 4];
    let mut elapsed = [0u128; 4];
    let mut total = [0usize; 4];
    for (i, text) in tests.iter().enumerate() {
        let prompt = words(v, text);
        assert!(known.iter().all(|c| c.p != prompt));
        let mut sequences: [Vec<usize>; 4] = std::array::from_fn(|_| Vec::with_capacity(64));
        let mut timings = [0u128; 4];
        for r in 0..4 {
            let j = if i < 4 { (i + r) % 4 } else { (i + 3 - r) % 4 };
            let start = Instant::now();
            let mut kv = Cache::new();
            team::set(true);
            let mut t = prompt[0];
            for pos in 0..prompt.len() - 1 + 64 {
                let emit = pos >= prompt.len() - 1;
                let mut proposal = usize::MAX;
                let y = match modes[j] {
                    TeamDense => lab.dense.striped::<false, true, false>(
                        t,
                        &mut kv,
                        &lab.table,
                        &lab.first,
                        &mut lab.tiles,
                    ),
                    TeamFine => lab.panels.striped::<true, true, false>(
                        t,
                        &mut kv,
                        &lab.table,
                        &lab.first,
                        &mut lab.tiles,
                    ),
                    Front => lab.panels.resume::<3, 4, 3>(
                        t,
                        &mut kv,
                        &lab.table,
                        &lab.first,
                        &mut lab.tiles,
                        |_| {},
                    ),
                    GuardRapid => lab.panels.resume::<3, 3, 3>(
                        t,
                        &mut kv,
                        &lab.table,
                        &lab.first,
                        &mut lab.tiles,
                        |x| {
                            if emit {
                                proposal = lab.direct.pick(x)
                            }
                        },
                    ),
                    _ => unreachable!(),
                };
                if emit {
                    t = if modes[j] == GuardRapid {
                        lab.bound.hinted::<true>(&y, proposal, &lab.short)
                    } else {
                        lab.bound.pick(&y)
                    };
                    sequences[j].push(t);
                    if t == 2 {
                        break;
                    }
                } else {
                    t = prompt[pos + 1];
                }
            }
            team::set(false);
            timings[j] = start.elapsed().as_nanos();
        }
        assert_eq!(sequences[1], sequences[3]);
        for j in 0..4 {
            let ids = &sequences[j];
            let matched = ids == &sequences[0];
            let first = (0..ids.len().max(sequences[0].len()))
                .find(|&k| ids.get(k) != sequences[0].get(k))
                .map_or(0, |k| k + 1);
            let count = ids.len() - (ids.last() == Some(&2)) as usize;
            good[j] += matched as usize;
            elapsed[j] += timings[j];
            total[j] += count;
            writeln!(
                log,
                "empty{i}\t{:?}\t{}\t{count}\t{}\t{}\t{first}",
                modes[j],
                prompt.len(),
                timings[j],
                matched as usize
            )
            .unwrap();
        }
    }
    fs::write(out.join("empty.tsv"), log).unwrap();
    println!(
        "Empty caches | 8 new starts including prompt time | {}",
        (0..4)
            .map(|j| format!(
                "{:?} {:.1} tok/s {}/8",
                modes[j],
                total[j] as f64 * 1e9 / elapsed[j] as f64,
                good[j]
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
}
