use super::*;
pub fn generate(l: &mut Lab, v: &[&str], cases: &[Case], out: &Path) {
    let mut bank = String::new();
    let mut steps = 0;
    let mut starts = 0;
    team::set(true);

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
                    write!(
                        bank,
                        "{}",
                        p.iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                    .unwrap();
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
                        let gold = l.h.pick(&x);
                        let peak = l.h.scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut top = [(f32::NEG_INFINITY, usize::MAX); 16];
                        for (r, &s) in l.h.scores.iter().enumerate() {
                            if s < top[15].0 {
                                continue;
                            }
                            let token = l.h.token16(r);
                            let at = top.partition_point(|&(score, id)| {
                                score > s || (score == s && id < token)
                            });
                            if at < 16 {
                                top.copy_within(at..15, at + 1);
                                top[at] = (s, token);
                            }
                        }
                        assert_eq!(gold, top[0].1);
                        write!(bank, "\t{gold}").unwrap();
                        for &(s, id) in &top[1..] {
                            write!(bank, ",{}:{}", id, ((peak - s) * 256.).round() as u32).unwrap();
                        }
                        steps += 1;
                        if gold == 2 {
                            break;
                        }
                        p.push(gold);
                    }
                    writeln!(bank).unwrap();
                }
            }
        }
    }
    team::set(false);
    assert_eq!((starts, steps), (512, 32705));
    fs::write(out.join("teacher.tsv"), bank).unwrap();
    println!("TT21 | {steps} training decisions in {starts} streams | 16 scores each");
}
