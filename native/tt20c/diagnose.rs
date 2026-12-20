// Offline analysis only. The two frozen branches are already trained before
// opening any test traces. No labels, predictions or edits flow back into them.
fn ids(raw: &str) -> Vec<usize> {
    raw.strip_prefix('[')
        .unwrap()
        .strip_suffix(']')
        .unwrap()
        .split(", ")
        .map(|s| s.parse().unwrap())
        .collect()
}
pub fn diagnose(l: &Lessons, branches: &[Branch; 2], path: &Path, out: &Path) {
    let mut report=String::from("case\tmode\tn\thit4\toutside\tno_vote\toutscored\thit12\trescued\tlost\tfirst4\tfirst_reason\tfirst12\ttop8\n");
    let mut overlaps = String::from("case\tseen_decisions\tfirst_seen\n");
    let learned: std::collections::BTreeSet<_> =
        l.data.iter().map(|(hist, _)| hist.as_slice()).collect();
    let mut total = 0;
    let mut examples = 0;
    let mut groups: [BTreeMap<Features, BTreeMap<usize, usize>>; 2] = Default::default();
    for group in [
        "warm", "cold", "novel", "extended", "holdout", "extra", "blind", "second",
    ] {
        let traces = fs::read_to_string(path.join(format!("{group}.ids"))).unwrap();
        for row in traces.lines() {
            let col: Vec<_> = row.split('\t').collect();
            if col[1] != "Dense" {
                continue;
            }
            let p = ids(col[2]);

            let seq = ids(col[4]);
            let mut follow = p.clone();
            let (mut seen, mut first) = (0, 0);
            for (idx, &id) in seq.iter().enumerate() {
                if learned.contains(follow.as_slice()) {
                    seen += 1;
                    if first == 0 {
                        first = idx + 1;
                    }
                }
                follow.push(id);
            }
            writeln!(overlaps, "{}\t{seen}\t{first}", col[0]).unwrap();
            total += seq.len();
            examples += 1;
            for (i, b) in branches.iter().enumerate() {
                let mut p = p.clone();
                let mut stats = [0usize; 7];
                let (mut first, mut why, mut first12, mut top8) = (0, "same", 0, 0);
                for (pos, &t) in seq.iter().enumerate() {
                    let f = addressed(&p, &l.tables, b.mode);
                    *groups[i].entry(f).or_default().entry(t).or_default() += 1;
                    let mut y = vec![0i32; b.size()];
                    let mut active = vec![false; b.size()];
                    for j in f {
                        for (k, s) in b.short[j] {
                            y[k as usize] += s as i32;
                            active[k as usize] |= s != 0;
                        }
                    }
                    let pred = b.fast::<true>(&p, &l.tables).0;
                    let wide = b.fast::<false>(&p, &l.tables).0;
                    assert_eq!(b.labels[(0..y.len()).min_by_key(|&j| -y[j]).unwrap()], pred);
                    let gold = b.labels.iter().position(|id| *id == t);
                    if let Some(g) = gold {
                        let ahead = y
                            .iter()
                            .enumerate()
                            .filter(|&(j, &v)| v > y[g] || (v == y[g] && j < g))
                            .count();
                        top8 += usize::from(ahead < 8);
                    }
                    let reason = if pred == t {
                        0
                    } else if let Some(g) = gold {
                        if active[g] {
                            3
                        } else {
                            2
                        }
                    } else {
                        1
                    };
                    stats[reason] += 1;
                    stats[4] += usize::from(wide == t);
                    stats[5] += usize::from(wide == t && pred != t);
                    stats[6] += usize::from(wide != t && pred == t);
                    if first == 0 && pred != t {
                        first = pos + 1;
                        why = ["same", "outside", "no_vote", "outscored"][reason];
                    }
                    if first12 == 0 && wide != t {
                        first12 = pos + 1;
                    }
                    p.push(t);
                }
                write!(
                    report,
                    "{}\t{}\t{}",
                    col[0],
                    ["More", "Recall"][i],
                    seq.len()
                )
                .unwrap();
                for x in stats {
                    write!(report, "\t{x}").unwrap();
                }
                writeln!(report, "\t{first}\t{why}\t{first12}\t{top8}").unwrap();
            }
        }
    }
    assert_eq!((examples, total), (144, 11456));
    let mut bins = String::from("mode\tdistinct_features\tconflicting_features\tminimum_errors\n");
    for (i, map) in groups.into_iter().enumerate() {
        let conflicts = map.values().filter(|c| c.len() > 1).count();
        let minimum = total
            - map
                .values()
                .map(|c| c.values().max().unwrap())
                .sum::<usize>();
        writeln!(
            bins,
            "{}\t{}\t{}\t{}",
            ["More", "Recall"][i],
            map.len(),
            conflicts,
            minimum
        )
        .unwrap();
    }
    fs::write(out.join("overlap.tsv"), overlaps).unwrap();
    fs::write(out.join("reasons.tsv"), report).unwrap();
    fs::write(out.join("features.tsv"), bins).unwrap();
    println!("TT20C | {examples} starts | {total} fixed decisions per draft");
}
