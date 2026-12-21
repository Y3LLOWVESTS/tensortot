// Run precisely one frozen recipe, without mutation or candidate selection.
pub fn catalog_run(
    l: &mut Lab,
    all: &[Case],
    v: &[&str],
    cache: &Path,
    out: &Path,
    engine: &str,
    id: &str,
    suite: &str,
) {
    assert!(matches!(suite, "stress" | "full"));
    let f = Fields::fit(cache, all, v, l.dense.field_drives());
    let refs = references(
        l,
        all.iter()
            .filter(|p| suite == "full" || STRESS.contains(&p.label.as_str()) || p.set == "dev"),
    );
    assert_eq!(refs.len(), if suite == "full" { 160 } else { 15 });
    if engine == "tt24" {
        let c = configs(false)
            .into_iter()
            .find(|c| c.id() == id && c.repair == 0)
            .expect("Unknown TT24 model");
        atomic(&out.join("header.tsv"), &format!("{HEADER}\n"));
        let r = trial(l, &f, c, &refs, out);
        println!("{id} | {:.0} draft tok/s | {:.2}x Dense | {} hits | {} covered | {}/{} complete replies",r.rate,r.x,r.hit,r.cover,r.matched,r.n);
    } else if engine == "tt25" {
        let m = Variant::parse(id);
        assert_eq!(m.c.repair, 0);
        assert!(
            m.c.family < 12
                && (4..=64).contains(&m.c.width)
                && (1..=16).contains(&m.c.min)
                && m.c.weight <= 8
                && (1..=8).contains(&m.base)
                && (1..=4).contains(&m.ctx)
                && m.trust <= 3
                && (-4..=4).contains(&m.gain)
                && m.extra <= 11
        );
        let r = benchmark(&f, m, &refs, "PROFILE".into(), 0, 600.);
        atomic(
            &out.join("result.tsv"),
            &format!("{FRONT_HEADER}\n{}", r.line()),
        );
        let mut details = String::from("case\tmatch\tfirst_difference\tgold_ids\tgenerated_ids\n");
        for a in &refs {
            let x = emit(&f, m, a.p);
            let d = if x.ids == a.gold {
                0
            } else {
                1 + x
                    .ids
                    .iter()
                    .zip(&a.gold)
                    .take_while(|(x, y)| x == y)
                    .count()
            };
            writeln!(
                details,
                "{}\t{}\t{}\t{:?}\t{:?}",
                a.p.label,
                usize::from(d == 0),
                d,
                a.gold,
                x.ids
            )
            .unwrap();
        }
        atomic(&out.join("reply-ids.tsv"), &details);
        println!("{id} | {:.0} draft tok/s | {:.2}x Dense | {}/{} hits | {}/{} covered | {}/{} complete replies",r.rate,r.x,r.hit,r.n,r.cover,r.n,r.matched,r.prompts);
    } else {
        panic!("Unknown model engine")
    }
}
