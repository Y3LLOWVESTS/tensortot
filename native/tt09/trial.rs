use super::{team, Case};
use std::{fmt::Write as _, fs, path::Path, time::Instant};
#[derive(Default)]
pub struct Record {
    pub ids: Vec<usize>,
    ns: u64,
    after: u64,
}
impl Record {
    fn eos(&self) -> bool {
        self.ids.last() == Some(&2)
    }
    fn count(&self) -> usize {
        self.ids.len() - self.eos() as usize
    }
}
pub fn measure(cap: usize, mut step: impl FnMut() -> usize) -> Record {
    let mut ids = Vec::with_capacity(cap);
    let begin = Instant::now();
    team::set(true);
    ids.push(step());
    let first = Instant::now();
    for _ in 1..cap {
        if ids.last() == Some(&2) {
            break;
        }
        ids.push(step());
    }
    team::set(false);
    let end = Instant::now();
    Record {
        ids,
        ns: (end - begin).as_nanos() as u64,
        after: (end - first).as_nanos() as u64,
    }
}
pub struct Ledger {
    log: String,
    requests: String,
}
impl Ledger {
    pub fn new() -> Self {
        Self{log:"model\tset\tcase\tmode\trep\torder\toutputs\tns\tafter_first_ns\tstop\tfirst_diff_vs_dense\n".into(),requests:String::new()}
    }
    pub fn save(&self, out: &Path) {
        fs::write(out.join("decode.tsv"), &self.log).unwrap();
        fs::write(out.join("cases.jsonl"), &self.requests).unwrap();
    }
}
#[derive(Default)]
struct Stats {
    ns: u64,
    tokens: usize,
    matched: usize,
    wins: usize,
    ratios: Vec<f64>,
}
pub struct Trial<'a> {
    model: &'a str,
    names: &'a [&'a str],
    pair: &'a [usize],
    rows: Vec<Stats>,
}
impl<'a> Trial<'a> {
    pub fn new(model: &'a str, names: &'a [&'a str], pair: &'a [usize]) -> Self {
        assert_eq!(names.len(), pair.len());
        Self {
            model,
            names,
            pair,
            rows: (0..names.len()).map(|_| Stats::default()).collect(),
        }
    }
    pub fn play(
        &mut self,
        c: &Case,
        index: usize,
        book: &mut Ledger,
        mut run: impl FnMut(usize) -> Record,
    ) -> Vec<Record> {
        let n = self.names.len();
        let mut a: Vec<Record> = (0..n).map(|_| Record::default()).collect();
        let mut times = vec![0u64; n];
        for rep in 0..2 {
            for pos in 0..n {
                let arm = (index + if rep == 0 { pos } else { n - 1 - pos }) % n;
                let r = run(arm);
                assert!(r.ns > 0 && (r.eos() || r.ids.len() == c.limit));
                if rep > 0 {
                    assert_eq!(a[arm].ids, r.ids, "drift {} {}", c.label, self.names[arm]);
                }
                times[arm] += r.ns;
                a[arm] = r;
            }
            for i in 0..n {
                let m = self.names[i];
                let r = &a[i];
                assert_eq!(a[self.pair[i]].ids, r.ids, "paired {} {}", c.label, m);
                let gold = &a[0].ids;
                let diff = (0..gold.len().max(r.ids.len()))
                    .find(|&j| gold.get(j) != r.ids.get(j))
                    .map_or(0, |v| v + 1);
                let ord = (i + n - index % n) % n;
                let ord = if rep == 0 { ord } else { n - 1 - ord };
                let count = r.count();
                let stop = if r.eos() { "eos" } else { "limit" };
                writeln!(
                    book.log,
                    "{}\t{}\t{}\t{m}\t{rep}\t{ord}\t{count}\t{}\t{}\t{stop}\t{diff}",
                    self.model, c.set, c.label, r.ns, r.after
                )
                .unwrap();
                let row = &mut self.rows[i];
                row.ns += r.ns;
                row.tokens += count;
                if rep == 0 {
                    row.matched += usize::from(diff == 0);
                    writeln!(book.requests,"{{\"model\":\"{}\",\"case\":\"{}\",\"mode\":\"{m}\",\"prompt\":{:?},\"cap\":{},\"ids\":{:?},\"stop\":\"{stop}\"}}",self.model,c.label,c.p,c.limit,&r.ids[..count]).unwrap();
                }
            }
        }
        for (i, row) in self.rows.iter_mut().enumerate() {
            row.ratios
                .push(times[self.pair[i]] as f64 / times[i] as f64);
            row.wins += usize::from(times[self.pair[i]] > times[i]);
        }
        a
    }
    pub fn show(&mut self) {
        let rates: Vec<f64> = self
            .rows
            .iter()
            .map(|r| r.tokens as f64 * 1e9 / r.ns as f64)
            .collect();
        for (i, r) in self.rows.iter_mut().enumerate() {
            r.ratios.sort_by(f64::total_cmp);
            let n = r.ratios.len();
            let med = (r.ratios[n / 2] + r.ratios[(n - 1) / 2]) * 0.5;
            let base = self.pair[i];
            let note = if i == base {
                "control".to_string()
            } else {
                format!(
                    "{:.3}x median {:.3}x faster {}/{n}",
                    rates[i] / rates[base],
                    med,
                    r.wins
                )
            };
            println!(
                "{:15} {:7.1} tok/s | {note} | dense {}/{n}",
                self.names[i], rates[i], r.matched
            );
        }
    }
}
