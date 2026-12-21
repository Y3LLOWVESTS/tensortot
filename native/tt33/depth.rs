// Repeat the failed decision with four independent branches of the same
// unguarded cache. The next audit step always uses the untouched branch.
fn depth33(l: &mut Lab, e: &Lab33, refs: &[(usize, Ref)], out: &Path) {
    let mut report = String::from(
        "case\tstep\tgold\ttwo\ttrigger\tgap_to_gold\trebuild1\trebuild4\trebuild16\trebuild_all\n",
    );
    let mut errors = 0;
    let mut flagged = 0;
    let mut fixes = [0usize; 4];
    team::set(true);
    for (_, a) in refs {
        let mut history = a.p.p.clone();
        let mut fast = Cache::new();
        let initial = history.len() - 1;
        for &t in &history[..initial] {
            precise33(l, &e.plan, t, &mut fast);
        }
        for (i, &gold) in a.gold.iter().enumerate() {
            let y = l
                .panels
                .digits33::<2>(*history.last().unwrap(), &mut fast, &l.first);
            let guess = l.h.pick(&y);
            if guess != gold {
                errors += 1;
                let row = e.head.row(guess);
                let peak = l.h.scores[row];
                let gap = peak - l.h.scores[e.head.row(gold)];
                let danger =
                    l.h.scores
                        .iter()
                        .enumerate()
                        .any(|(j, &v)| head::risk33(e.head, row, j, peak - v, e.radius));
                flagged += usize::from(danger);
                let mut corrected = [0usize; 4];
                for (j, window) in [1, 4, 16, usize::MAX].into_iter().enumerate() {
                    let mut k = fast.fork();
                    let from = initial.max(history.len().saturating_sub(window));
                    k.rewind(from);
                    let mut last = [0.; 288];
                    for &t in &history[from..] {
                        last = precise33(l, &e.plan, t, &mut k);
                    }
                    assert_eq!(k.position(), history.len());
                    corrected[j] = l.h.pick(&last);
                    fixes[j] += usize::from(corrected[j] == gold);
                }
                writeln!(
                    report,
                    "{}\t{}\t{}\t{}\t{}\t{:.7}\t{}\t{}\t{}\t{}",
                    a.p.label,
                    i + 1,
                    gold,
                    guess,
                    usize::from(danger),
                    gap,
                    corrected[0],
                    corrected[1],
                    corrected[2],
                    corrected[3]
                )
                .unwrap();
            }
            history.push(gold);
        }
    }
    team::set(false);
    atomic(&out.join("depth.tsv"), &report);
    if errors > 0 {
        println!("Same-cache audit | {} wrong on Two | {} flagged | restored by 1/4/16/all positions {}/{}/{}/{}",errors,flagged,fixes[0],fixes[1],fixes[2],fixes[3]);
    } else {
        println!(
            "Same-cache audit | Two made no reference-prefix errors. Repair depth is inconclusive."
        );
    }
}
