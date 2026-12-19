// Longer continuations. Each timing covers only decode. No holdout is used for fitting.
use super::*;
const LONG: [&str; 8] = [
    "A man and a woman",
    "On a hot day the little dog",
    "I had a little red ball",
    "The boy was very happy",
    "One day a girl and a boy",
    "A small cat went to the house",
    "In the morning the sun was",
    "The little girl had a friend",
];
const EXTRA: [&str; 8] = [
    "It was cold in the house",
    "My friend had a big dog",
    "The boy went to the water",
    "One night a little girl",
    "A happy cat and a small dog",
    "There was a red ball",
    "The sun was hot and the water",
    "A man went to the house with a little",
];
const FINAL: [&str; 8] = [
    "A little boy had a dog",
    "The big red ball was in the water",
    "One day the cat and the girl",
    "The sun went down and it was",
    "A small girl had a friend",
    "On a cold night the little boy",
    "I went to the house and",
    "My little dog was happy",
];
pub fn run(lab: &mut Lab, v: &[&str], out: &Path) {
    let mut rows=String::from("set\tcase\tarm\toutputs\tns\tpositions\tsame_prefix\tfirst_live_difference\tidentical\tdense_retries\n");
    for (set, prompts) in [("long", LONG), ("extra", EXTRA), ("final", FINAL)] {
        let mut totals = [[0u128; 6]; 4];
        let arms = [0, 3, GUARD, FINE];
        for (i, text) in prompts.into_iter().enumerate() {
            let p = words(v, text);
            let mut runs: [(Vec<usize>, u128, usize); 4] =
                std::array::from_fn(|_| (Vec::with_capacity(64), 0, 0));
            for k in 0..4 {
                let j = (i + k) % 4;
                let mut kv = prefix(&lab.d, &p);
                let mut t = *p.last().unwrap();
                lab.retries = 0;
                let start = Instant::now();
                for _ in 0..64 {
                    t = lab.predict(arms[j], t, &mut kv).0;
                    if t == 2 {
                        break;
                    }
                    runs[j].0.push(t);
                }
                runs[j].1 = start.elapsed().as_nanos();
                runs[j].2 = lab.retries;
            }
            let gold = &runs[0].0;
            for (j, (ids, ns, retries)) in runs.iter().enumerate() {
                let mut same = gold.len();
                if j != 0 {
                    let mut kv = prefix(&lab.d, &p);
                    let mut t = *p.last().unwrap();
                    same = 0;
                    for &target in gold {
                        let id = lab.predict(arms[j], t, &mut kv).0;
                        same += usize::from(id == target);
                        t = target;
                    }
                }
                let diff = (0..gold.len().max(ids.len()))
                    .find(|&i| gold.get(i) != ids.get(i))
                    .map_or(0, |i| i + 1);
                writeln!(
                    rows,
                    "{set}\t{i}\t{}\t{}\t{ns}\t{}\t{same}\t{diff}\t{}\t{retries}",
                    ARMS[arms[j]],
                    ids.len(),
                    gold.len(),
                    gold == ids
                )
                .unwrap();
                let t = &mut totals[j];
                t[0] += ids.len() as u128;
                t[1] += ns;
                t[2] += gold.len() as u128;
                t[3] += same as u128;
                t[4] += u128::from(gold == ids);
                t[5] += *retries as u128;
            }
        }
        let base = totals[0][0] as f64 * 1e9 / totals[0][1] as f64;
        for (j, [n, ns, len, same, exact, retries]) in totals.into_iter().enumerate().skip(1) {
            let speed = n as f64 * 1e9 / ns as f64;
            println!("{set} | dense {base:.1} {} {speed:.1} tok/s {:.3}x | {same}/{len} IDs | {exact}/8 replies | {retries} retries",ARMS[arms[j]],speed/base);
        }
    }
    fs::write(out.join("confirm.tsv"), rows).unwrap();
}
