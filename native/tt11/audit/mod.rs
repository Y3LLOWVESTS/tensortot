use super::*;
pub fn probe(l: &mut Lab, s: &distill::Student, h: &Head, cases: &[Case], out: &Path, name: &str) {
    let mut rows = l.fit.order[..256].to_vec();
    rows.sort();
    let mut narrow = Short::new(h, &l.h, &rows);
    assert_eq!(narrow.tokens(), l.direct.tokens());
    let mut csv=String::from("case\tsteps\tcovered256\trapid\tinside_wrong\toutside\trescore256\trescoreAll\tlarger\tcoveredRank\trank\ttop8\tgap3\tgap3_wrong\tbigram\tadjacent_hits\twinners\tfold\tfold_same_rank\n");
    let mut totals = [0usize; 18];
    team::set(true);
    for c in cases {
        let mut kv = prefix(&l.dense, &c.p);
        let mut q = kv.fork();
        let mut folded = kv.fork();
        let mut t = *c.p.last().unwrap();
        let mut n = [0usize; 18];
        let mut prev = false;
        for _ in 0..c.limit {
            let z = l.early(t, &mut q);
            let y = l.dense.step(t, &mut kv);
            let id = l.h.pick(&y);
            let inside = narrow.tokens().binary_search(&id).is_ok();
            assert_eq!(inside, narrow.pick(&y) == id);
            let (r, gap) = distill::choice(&l.direct, &z);
            assert_eq!(r, l.direct.pick(&z));
            let predicted = l.fit.early.apply(&z);
            let second = narrow.pick(&predicted);
            let full = l.h.quick(&predicted);
            let bigger = s.larger.pick(&z);
            let rated = s.rank.pick(&z);
            let valid = s.rank.tokens().binary_search(&id).is_ok();
            let scores = l.direct.scores(&z);
            let top = l
                .direct
                .tokens()
                .binary_search(&id)
                .map(|j| {
                    scores
                        .iter()
                        .enumerate()
                        .filter(|&(k, &a)| a > scores[j] || (a == scores[j] && k < j))
                        .count()
                        < 8
                })
                .unwrap_or(false);
            let correct = r == id;
            let fast = s.folded.pick(l, t, &mut folded).0;
            for (dst, v) in n.iter_mut().zip([
                true,
                inside,
                correct,
                inside && !correct,
                !inside,
                second == id,
                full == id,
                bigger == id,
                valid,
                rated == id,
                top,
                gap >= 3.,
                gap >= 3. && !correct,
                s.freq[t].0 == id,
                prev && correct,
                s.winners.pick(&z) == id,
                fast == id,
                fast == rated,
            ]) {
                *dst += v as usize
            }
            prev = correct;
            t = id;
            if t == 2 {
                break;
            }
        }
        assert_eq!(n[0], n[2] + n[3] + n[4]);
        write!(csv, "{}", c.label).unwrap();
        for (a, b) in totals.iter_mut().zip(n) {
            *a += b;
            write!(csv, "\t{b}").unwrap();
        }
        csv.push('\n');
    }
    team::set(false);
    fs::write(out.join(format!("{name}-audit.tsv")), csv).unwrap();
    let n = totals;
    println!("{name} dense prefixes | {} steps | Rapid {} correct, {} unavailable, {} ranked wrong | score gap >=3 wrong {}/{}",n[0],n[2],n[4],n[3],n[12],n[11]);
    println!("Reproject narrow/all {} / {} | Larger {} | Winners {} | Rank {} (coverage {}) | Fold {} | Rapid top eight {}",n[5],n[6],n[7],n[15],n[9],n[8],n[16],n[10]);
}
// Offline positive and negative controls. No answers enter a live decoder.
pub fn check_pair(l: &mut Lab, c: &Case) {
    team::set(true);
    let mut one = prefix(&l.dense, &c.p);
    let mut pair = one.fork();
    let mut t = *c.p.last().unwrap();
    for i in 0..10 {
        let p = one.position();
        let y = l.dense.step(t, &mut one);
        let a = l.h.pick(&y);
        let proposal = if i % 2 == 0 { a } else { (a + 1) % 32000 };
        let both = l.dense.twin([t, proposal], &mut pair, &l.tiles);
        assert_eq!(y.map(f32::to_bits), both[0].map(f32::to_bits));
        assert_eq!(a, l.bound.pick(&both[0]));
        pair.same_position(&one, p);
        let y2 = l.dense.step(proposal, &mut one);
        assert_eq!(y2.map(f32::to_bits), both[1].map(f32::to_bits));
        pair.same_position(&one, p + 1);
        if proposal != a {
            one.rewind(p + 1);
            pair.rewind(p + 1);
            t = a;
        } else {
            t = l.h.pick(&y2);
            assert_eq!(t, l.bound.pick(&both[1]));
        }
    }
    team::set(false);
}
