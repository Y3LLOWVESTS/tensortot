pub struct Sample {
    pub stream: usize,
    pub past: Vec<usize>,
    pub top: [(usize, u32); 16],
}
impl Lessons {
    pub fn restore(lab: &Lab, cases: &[Case], cache: &Path) -> (Self, Vec<Sample>) {
        let mut samples = Vec::new();
        let mut small = 0;
        let mut split = 0;
        let mut labels = Vec::new();
        let mut index = vec![usize::MAX; 32000];
        let mut data = Vec::new();
        let mut counts = vec![0; 32000];
        let raw = fs::read_to_string(cache.join("teacher.tsv")).unwrap();
        for (stream, line) in raw.lines().enumerate() {
            let mut fields = line.split('\t');
            let mut p: Vec<usize> = fields
                .next()
                .unwrap()
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect();
            if stream == 256 {
                split = data.len();
                small = labels.len();
            }
            for row in fields {
                assert!(cases.iter().all(|c| !p.starts_with(&c.p)));
                let mut pairs = row.split(',');
                let top = std::array::from_fn(|_| {
                    let s = pairs.next().unwrap();
                    let (id, gap) = s.split_once(':').unwrap_or((s, "0"));
                    (id.parse::<usize>().unwrap(), gap.parse::<u32>().unwrap())
                });
                assert!(pairs.next().is_none());
                let gold = top[0].0;
                if index[gold] == usize::MAX {
                    index[gold] = labels.len();
                    labels.push(gold);
                }
                if stream < 256 {
                    counts[*p.last().unwrap()] += 1;
                }
                data.push((p.clone(), index[gold]));
                samples.push(Sample {
                    stream,
                    past: p.clone(),
                    top,
                });
                p.push(gold);
            }
        }
        assert_eq!((data.len(), labels.len()), (32705, 969));
        let tables = lab.dense.addresses(&counts);
        (
            Self {
                small,
                split,
                data,
                labels,
                tables,
            },
            samples,
        )
    }
}
// Return the exact integer vote sum in the same label order as TT20D.
// The recurrent scorer only needs the candidates with positive net support.
impl Branch {
    pub fn add_votes(&self, p: &[usize], t: &model::Address, score: &mut [i32; 1024]) {
        assert!(self.labels.len() <= score.len());
        for j in addressed(p, t, self.mode) {
            for &(k, s) in &self.short[j] {
                score[k as usize] += s as i32;
            }
        }
    }
}
