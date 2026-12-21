// Fixed recipes. No scanning or changes to the saved model profiles.
fn recipe(which: usize) -> Variant {
    let text = if which == 0 {
        include_str!("../../research-models/profiles/tt24-suffix-blend-wide.tsv")
    } else {
        include_str!("../../research-models/profiles/tt25-frontier-gradient-wide.tsv")
    };
    let id = text.lines().nth(1).unwrap().split('\t').nth(2).unwrap();
    let v = if which == 0 {
        Variant::parse(&format!("{id}-a4-c2-t0-g0-e0"))
    } else {
        Variant::parse(id)
    };
    assert_eq!((v.c.family, v.c.repair), (3, 0));
    v
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy33 {
    Proof,
    Three,
    Two,
    Four,
    Anchor,
}
use Policy33::*;
const MODES33: [Policy33; 5] = [Proof, Three, Two, Four, Anchor];
const NAMES33: [&str; 5] = ["Proof24", "Three", "Two", "Replay4", "ReplayAll"];
struct Lab33<'a> {
    fields: Fields,
    v: Variant,
    plan: model::Plan,
    bands: head::Bands,
    head: &'a Head,
    radius: f64,
}

fn precise33(l: &Lab, plan: &model::Plan, t: usize, k: &mut Cache) -> State {
    l.panels
        .step15::<4, false>(t, k, &l.first, &l.tiles, plan, &mut [0; 6])
}

// Hold the teacher prefix fixed as the two numerical paths drift apart.
// Only training streams contribute to the empirical radius.
fn calibrate33(l: &mut Lab, head: &Head, plan: &model::Plan, cache: &Path, all: &[Case]) -> f64 {
    let file = fs::read_to_string(cache.join("teacher.tsv")).unwrap();
    let mut peak = 0f64;
    let mut count = 0usize;
    let mut wrong = 0usize;
    let mut streams = 0;
    let mut exact = vec![0f32; head::ROWS];
    team::set(true);
    for (seq, line) in file.lines().enumerate() {
        if seq % 16 != (seq / 16) % 8 {
            continue;
        }
        streams += 1;
        let mut split = line.split('\t');
        let mut ids: Vec<usize> = split
            .next()
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        let mut ka = Cache::new();
        let mut kb = Cache::new();
        for &t in &ids[..ids.len() - 1] {
            precise33(l, plan, t, &mut ka);
            precise33(l, plan, t, &mut kb);
        }
        for row in split {
            assert!(all.iter().all(|c| !ids.starts_with(&c.p)));
            let t = *ids.last().unwrap();
            let gold: usize = row.split(',').next().unwrap().parse().unwrap();
            let full = precise33(l, plan, t, &mut ka);
            let fast = l.panels.digits33::<2>(t, &mut kb, &l.first);
            let right = l.h.pick(&full);
            exact.copy_from_slice(&l.h.scores);
            let top = l.h.pick(&fast);
            wrong += usize::from(top != right);
            let a = head.row(top);
            let truth = head.row(right);
            let fast_scores = &l.h.scores;
            for (b, &u) in fast_scores.iter().enumerate() {
                if b == a {
                    continue;
                }
                let gap = fast_scores[a] - u;
                if gap > 0.25 && b != truth {
                    continue;
                }
                let drop = f64::from(gap) - f64::from(exact[a] - exact[b]);
                if drop <= 0. {
                    continue;
                }
                let d = head::separation33(head, a, b);
                if d > 0. {
                    peak = peak.max(drop / d);
                }
            }
            count += 1;
            ids.push(gold);
        }
    }
    team::set(false);
    assert!(streams == 32 && count > 0 && peak.is_finite());
    let r = (peak * 1.25).max(0.001);
    println!("Calibration | {streams} training streams | {count} steps | {wrong} changed winners | peak {:.6} | frozen radius {:.6}",peak,r);
    r
}

#[derive(Default)]
struct StepStats33 {
    ids: Vec<usize>,
    elapsed: u128,
    pre: u128,
    body: u128,
    head_ns: u128,
    retry: u128,
    flags: usize,
    recomputed: usize,
    corrections: usize,
    audit_steps: usize,
    fixed: usize,
    lost: usize,
    missed: usize,
    raw_errors: usize,
    post_errors: usize,
}
impl Lab33<'_> {
    // The audit receives reference histories in a separate, untimed invocation.
    // Live invocations see the prompt and their own committed output only.
    fn run<const AUDIT: bool>(
        &mut self,
        l: &mut Lab,
        p: &Case,
        mode: Policy33,
        teacher: &[usize],
    ) -> StepStats33 {
        assert_eq!(AUDIT, !teacher.is_empty());
        let start = Instant::now();
        team::set(true);
        let mut z = StepStats33::default();
        let mut k = Cache::new();
        let mut q = Carry::default();
        let mut scratch = if mode == Proof {
            Some(Scratch::new())
        } else {
            None
        };
        let mut extra = Vec::with_capacity(64);
        let mut seen = Vec::with_capacity(p.p.len() + p.limit);
        seen.extend_from_slice(&p.p);
        let mut shadow = if AUDIT && mode == Anchor {
            Some(Cache::new())
        } else {
            None
        };
        for &t in &p.p[..p.p.len() - 1] {
            precise33(l, &self.plan, t, &mut k);
            if let Some(kref) = shadow.as_mut() {
                precise33(l, &self.plan, t, kref);
            }
        }
        if mode == Proof {
            for &t in &p.p {
                q.push(t, &self.fields.anchors, &self.fields.drives);
            }
        }
        let mut mark = k.position();
        z.pre = start.elapsed().as_nanos();
        let guarded = mode == Four || mode == Anchor;
        let cap = if AUDIT { teacher.len() } else { p.limit };
        z.ids.reserve(cap);
        for i in 0..cap {
            let t = *seen.last().unwrap();
            assert_eq!(k.position() + 1, seen.len());
            let clock = Instant::now();
            let y = match mode {
                Proof => precise33(l, &self.plan, t, &mut k),
                Three => l.panels.digits33::<3>(t, &mut k, &l.first),
                _ => l.panels.digits33::<2>(t, &mut k, &l.first),
            };
            z.body += clock.elapsed().as_nanos();
            let clock = Instant::now();
            let (draft, danger) = match mode {
                Proof => {
                    let h = select(&self.fields, &q, self.v, scratch.as_mut().unwrap(), None).token;
                    (
                        self.bands
                            .seeded::<true, false>(&mut l.bound, self.head, &l.h, &y, h),
                        false,
                    )
                }
                Four | Anchor => {
                    self.bands
                        .screen33(&mut l.bound, self.head, &y, self.radius, &mut extra)
                }
                _ => (
                    self.bands
                        .pick::<true, false>(&mut l.bound, self.head, &l.h, &y),
                    false,
                ),
            };
            z.head_ns += clock.elapsed().as_nanos();
            let reference_y = if AUDIT {
                let actual = l.h.pick(&y);
                assert_eq!(
                    draft,
                    actual,
                    "bounded head disagreement on {} at {}",
                    p.label,
                    i + 1
                );
                if guarded {
                    let a = self.head.row(actual);
                    let best = l.h.scores[a];
                    let flag =
                        l.h.scores
                            .iter()
                            .enumerate()
                            .any(|(b, &s)| head::risk33(self.head, a, b, best - s, self.radius));
                    assert_eq!(
                        danger,
                        flag,
                        "missed near contender on {} at {}",
                        p.label,
                        i + 1
                    );
                }
                z.audit_steps += 1;
                shadow
                    .as_mut()
                    .map(|kref| precise33(l, &self.plan, t, kref))
            } else {
                None
            };
            let mut answer = draft;
            if danger {
                let clock = Instant::now();
                z.flags += 1;
                let end = k.position();
                let from = if mode == Four {
                    mark.max(end.saturating_sub(4))
                } else {
                    mark
                };
                assert!(from < end && end == seen.len());
                k.rewind(from);
                let mut last = [0.; 288];
                for &id in &seen[from..end] {
                    last = precise33(l, &self.plan, id, &mut k);
                }
                assert_eq!(k.position(), end);
                z.recomputed += end - from;
                mark = end;
                answer = self
                    .bands
                    .pick::<true, false>(&mut l.bound, self.head, &l.h, &last);
                z.corrections += usize::from(answer != draft);
                z.retry += clock.elapsed().as_nanos();
                if AUDIT {
                    assert_eq!(l.h.pick(&last), answer);
                    if let Some(ideal) = reference_y {
                        assert_eq!(
                            last.map(f32::to_bits),
                            ideal.map(f32::to_bits),
                            "replay state at {}",
                            i + 1
                        );
                        Fused::compare_cache(&k, shadow.as_ref().unwrap());
                    }
                }
            }
            z.ids.push(answer);
            let commit = if AUDIT {
                let gold = teacher[i];
                z.raw_errors += usize::from(draft != gold);
                z.missed += usize::from(!danger && draft != gold);
                z.fixed += usize::from(answer == gold && draft != gold);
                z.lost += usize::from(answer != gold && draft == gold);
                z.post_errors += usize::from(answer != gold);
                gold
            } else {
                answer
            };
            if mode == Proof {
                q.push(commit, &self.fields.anchors, &self.fields.drives);
            }
            if commit == 2 {
                break;
            }
            seen.push(commit);
        }
        drop((seen, shadow, k, extra, scratch));
        team::set(false);
        z.elapsed = start.elapsed().as_nanos();
        z
    }
}

#[derive(Default, Clone)]
struct Totals33 {
    ns: [u128; 2],
    proof_wins: usize,
    three_wins: usize,
    ntokens: usize,
    ok: usize,
    flags: usize,
    replayed: usize,
    changes: usize,
    pre: u128,
    body: u128,
    head: u128,
    retry: u128,
    raw: usize,
    missed: usize,
    post: usize,
    fixed: usize,
    lost: usize,
    audit_count: usize,
    audit_flags: usize,
    pass_count: usize,
}
impl Totals33 {
    fn rate(&self) -> f64 {
        self.ntokens as f64 * 1e9 / self.ns.iter().sum::<u128>() as f64
    }
    fn timing(&mut self, z: &StepStats33, pass: usize, matched: bool, proof: u128, three: u128) {
        self.ns[pass] += z.elapsed;
        self.proof_wins += usize::from(matched && z.elapsed < proof);
        self.three_wins += usize::from(matched && z.elapsed < three);
        self.ntokens += z.ids.len();
        self.ok += usize::from(matched);
        self.pass_count += 1;
        self.flags += z.flags;
        self.replayed += z.recomputed;
        self.changes += z.corrections;
        self.pre += z.pre;
        self.body += z.body;
        self.head += z.head_ns;
        self.retry += z.retry;
    }
    fn audit(&mut self, z: &StepStats33) {
        self.raw += z.raw_errors;
        self.post += z.post_errors;
        self.audit_flags += z.flags;
        self.audit_count += z.audit_steps;
        self.missed += z.missed;
        self.fixed += z.fixed;
        self.lost += z.lost;
    }
}
fn first33(a: &[usize], b: &[usize]) -> usize {
    if a == b {
        0
    } else {
        1 + a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }
}
include!("depth.rs");
pub fn direct(
    l: &mut Lab,
    head: &Head,
    all: &[Case],
    v: &[&str],
    cache: &Path,
    out: &Path,
    mode: &str,
) {
    let start = Instant::now();
    let fields = Fields::fit(cache, all, v, l.dense.field_drives());
    let plan = model::Plan::new(&l.dense);
    let bands = head::Bands::new(&l.bound);
    let radius = calibrate33(l, head, &plan, cache, all);
    let mut exp = Lab33 {
        fields,
        plan,
        v: recipe(0),
        head,
        bands,
        radius,
    };
    let mut group_names = vec!["TT32-historical", "TT32-repeat", "stress-extra", "new"];
    let mut groups: Vec<Vec<&Case>> = vec![vec![], vec![], vec![], vec![]];
    if mode == "full" {
        group_names.push("other");
        groups.push(vec![]);
    }
    for p in all {
        let difficulty = STRESS.contains(&p.label.as_str());
        let idx = if p.set == "tt33" {
            3
        } else if p.set == "tt32-fresh" {
            1
        } else if (difficulty || p.set == "dev") && groups[0].len() < 3 {
            0
        } else if difficulty {
            2
        } else if mode == "full" {
            4
        } else {
            continue;
        };
        assert!(!p.p.is_empty() && p.p.len() + p.limit <= 129 && p.limit > 0);
        groups[idx].push(p);
    }
    let counts = groups.iter().map(Vec::len).collect::<Vec<_>>();
    assert_eq!(counts[0], 3);
    assert_eq!(counts[1], 3);
    assert_eq!(counts[3], 3);
    let starts: usize = counts.iter().sum();
    println!(
        "TT33 | setup {:.2}s | {} starts {:?} | 2 mirrored passes | all replay timed",
        start.elapsed().as_secs_f64(),
        starts,
        counts
    );
    let mut goldlog = String::from("group\tcase\tprompt\tlimit\tdense_ns\tteam_ns\tids\n");
    let mut log=String::from("group\tcase\tmode\tpass\tcount\tns\tmatch\tfirst_error\tflags\treplayed\tchanged\tprefill_ns\tbody_ns\thead_ns\tretry_ns\tids\n");
    let mut audit = String::from(
        "group\tcase\tmode\tsteps\traw_wrong\tflags\tmissed\tfixed\tlost\tremaining\treplayed\n",
    );
    let mut report=String::from("group\tmode\tmatches\treplies\ttok_s\tvs_proof\tvs_three\tpass1_ns\tpass2_ns\tflags\treplayed\tretry_ns\n");
    let mut refs = vec![];
    let mut dense_sec = 0.;
    let mut team_sec = 0.;
    let mut n = 0;
    for (g, ps) in groups.iter().enumerate() {
        for a in references(l, ps.iter().copied()) {
            writeln!(
                goldlog,
                "{}\t{}\t{:?}\t{}\t{}\t{}\t{:?}",
                group_names[g],
                a.p.label,
                a.p.p,
                a.p.limit,
                (a.dense * 1e9).round() as u128,
                (a.team * 1e9).round() as u128,
                a.gold
            )
            .unwrap();
            dense_sec += a.dense;
            team_sec += a.team;
            n += a.gold.len();
            refs.push((g, a));
        }
    }
    atomic(&out.join("references.tsv"), &goldlog);
    let dense = n as f64 / dense_sec;
    let team = n as f64 / team_sec;
    println!(
        "Dense {:.1} | TeamDense {:.1} | {} reference decisions | 400x budget {:.3} us",
        dense,
        team,
        n,
        2500. / dense
    );
    let mut sums = vec![vec![Totals33::default(); 5]; groups.len() + 1];
    let combined = groups.len();
    let mut prior = vec![vec![Vec::<usize>::new(); 5]; refs.len()];
    let mut stable = [true; 5];
    for pass in 0..2 {
        for step in 0..starts {
            let i = if pass == 0 { step } else { starts - step - 1 };
            let (g, a) = &refs[i];
            let mut results: Vec<StepStats33> = (0..5).map(|_| StepStats33::default()).collect();
            for offset in 0..5 {
                let j = (i + if pass == 0 { offset } else { 4 - offset }) % 5;
                results[j] = exp.run::<false>(l, a.p, MODES33[j], &[]);
            }
            for (j, z) in results.iter().enumerate() {
                if pass == 0 {
                    prior[i][j] = z.ids.clone();
                } else if prior[i][j] != z.ids {
                    stable[j] = false;
                }
                let first = first33(&z.ids, &a.gold);
                writeln!(
                    log,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
                    group_names[*g],
                    a.p.label,
                    NAMES33[j],
                    pass + 1,
                    z.ids.len(),
                    z.elapsed,
                    usize::from(first == 0),
                    first,
                    z.flags,
                    z.recomputed,
                    z.corrections,
                    z.pre,
                    z.body,
                    z.head_ns,
                    z.retry,
                    z.ids
                )
                .unwrap();
                for group in [*g, combined] {
                    sums[group][j].timing(
                        z,
                        pass,
                        first == 0,
                        results[0].elapsed,
                        results[1].elapsed,
                    );
                }
            }
        }
    }
    atomic(&out.join("replies.tsv"), &log);
    for (g, a) in &refs {
        for j in [3, 4] {
            let z = exp.run::<true>(l, a.p, MODES33[j], &a.gold);
            assert_eq!(z.audit_steps, a.gold.len());
            assert_eq!(z.raw_errors + z.lost, z.post_errors + z.fixed);
            writeln!(
                audit,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                group_names[*g],
                a.p.label,
                NAMES33[j],
                z.audit_steps,
                z.raw_errors,
                z.flags,
                z.missed,
                z.fixed,
                z.lost,
                z.post_errors,
                z.recomputed
            )
            .unwrap();
            for group in [*g, combined] {
                sums[group][j].audit(&z);
            }
        }
    }
    atomic(&out.join("audit.tsv"), &audit);
    depth33(l, &exp, &refs, out);
    group_names.push("all");
    for (g, items) in sums.iter().enumerate() {
        for (j, t) in items.iter().enumerate() {
            writeln!(
                report,
                "{}\t{}\t{}\t{}\t{:.3}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\t{}",
                group_names[g],
                NAMES33[j],
                t.ok,
                t.pass_count,
                t.rate(),
                t.rate() / items[0].rate(),
                t.rate() / items[1].rate(),
                t.ns[0],
                t.ns[1],
                t.flags,
                t.replayed,
                t.retry
            )
            .unwrap();
        }
    }
    atomic(&out.join("groups.tsv"), &report);
    let s = &sums[combined];
    for (j, t) in s.iter().enumerate() {
        let us = |v: u128| v as f64 / t.ntokens as f64 / 1000.;
        println!("{:<10} {:7.1} tok/s | {:.2}x Dense | {:.3}x Proof | {}/{} replies | body/head/retry {:.2}/{:.2}/{:.2} us | flags {} replayed {} changed {}",NAMES33[j],t.rate(),t.rate()/dense,t.rate()/s[0].rate(),t.ok,t.pass_count,us(t.body),us(t.head),us(t.retry),t.flags,t.replayed,t.changes);
    }
    println!(
        "Screen checks passed against all {} distinct rows on both repair paths",
        head::ROWS
    );
    for j in [3, 4] {
        let t = &s[j];
        let same = stable[j] && t.ok == 2 * starts && t.post == 0;
        let controls_ok = (0..2).all(|c| stable[c] && s[c].ok == 2 * starts);
        let gains: [f64; 2] =
            std::array::from_fn(|pass| s[0].ns[pass].min(s[1].ns[pass]) as f64 / t.ns[pass] as f64);
        let better = gains.iter().all(|x| *x >= 1.03);
        let fresh = &sums[3][j];
        println!("{} fixed prefixes | {} flagged | {}/{} wrong before | {} fixed | {} missed | {} spoiled | {} left",NAMES33[j],t.audit_flags,t.raw,t.audit_count,t.fixed,t.missed,t.lost,t.post);
        let observed = if !same {
            "FAIL agreement"
        } else if !controls_ok {
            "INCONCLUSIVE control"
        } else if t.fixed == 0 {
            "INCONCLUSIVE no repairs demonstrated"
        } else if !better {
            "NO repeatable 3% gain"
        } else {
            "PASS sample"
        };
        println!(
            "{} | new {}/{} | faster control / trial by time {:.3}x {:.3}x | {} | 400x {}",
            NAMES33[j],
            fresh.ok,
            fresh.pass_count,
            gains[0],
            gains[1],
            observed,
            if same && controls_ok && t.rate() >= 400. * dense {
                "MET on sample"
            } else {
                "NOT MET"
            }
        );
    }
    if !stable.iter().all(|s| *s) {
        println!(
            "WARNING differing repeated IDs by mode, stable={:?}",
            stable
        );
    }
    if s[0].ok != 2 * starts {
        println!(
            "WARNING Proof24 differs from Dense. Inspect replies.tsv before interpreting speed."
        );
    }
}
