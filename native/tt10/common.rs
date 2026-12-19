use std::{fmt::Write as _, fs, path::Path};
pub struct Job {
    pub model: String,
    pub name: String,
    pub cap: usize,
    pub prompt: Vec<usize>,
}
pub fn jobs() -> Vec<Job> {
    include_str!("cases.tsv")
        .lines()
        .map(|line| {
            let mut c = line.split('\t');
            let model = c.next().unwrap().into();
            let name = c.next().unwrap().into();
            let cap = c.next().unwrap().parse().unwrap();
            let prompt: Vec<_> = c
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.parse::<usize>().unwrap())
                .collect();
            assert!(cap + prompt.len() <= 128 && !prompt.is_empty());
            Job {
                model,
                name,
                cap,
                prompt,
            }
        })
        .collect()
}
pub fn save(out: &Path, part: &str, results: &[(&Job, &str, Vec<usize>, u128)]) {
    let mut log = String::new();
    for &(job, arm, ref ids, ns) in results {
        let eos = ids.last() == Some(&2);
        let stop = if eos { "eos" } else { "limit" };
        let count = ids.len() - eos as usize;
        assert!(count == job.cap || eos);
        writeln!(log,"{{\"model\":\"{}\",\"case\":\"{}\",\"mode\":\"{arm}\",\"prompt\":{:?},\"cap\":{},\"ids\":{:?},\"stop\":\"{stop}\",\"ns\":{ns}}}",job.model,job.name,job.prompt,job.cap,&ids[..count]).unwrap();
    }
    fs::write(out.join(format!("{part}.jsonl")), log).unwrap();
}
