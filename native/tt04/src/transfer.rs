use super::*;
use std::collections::HashSet;
pub fn scan(m: &gguf::Model, label: &str, out: &Path) {
    let mut log=String::from("name\tkind\trows\tbytes\tunique_rows\trow_plan_bytes\taligned_blocks\trepeated_code_blocks\n");
    let mut totals = [0usize; 4];
    for t in &m.tensors {
        if t.rank != 2 {
            continue;
        }
        let data = t.data(m);
        let unique = data.chunks_exact(t.stride).collect::<HashSet<_>>().len();
        let plan = unique * t.stride + t.rows * if unique <= 65536 { 2 } else { 4 };
        let (mut blocks, mut repeated) = (0, 0);
        if t.name.starts_with("blk.") {
            let (size, skip, n) = match t.kind {
                2 => (18, 2, 16),
                6 => (22, 2, 20),
                8 => (34, 2, 32),
                12 => (144, 16, 128),
                14 => (210, 0, 192),
                _ => continue,
            };
            for j in (0..t.stride).step_by(size) {
                let cols = data
                    .chunks_exact(t.stride)
                    .map(|r| &r[j + skip..j + skip + n])
                    .collect::<HashSet<_>>()
                    .len();
                blocks += t.rows;
                repeated += t.rows - cols;
            }
        }
        totals[0] += data.len();
        totals[1] += plan.min(data.len());
        totals[2] += blocks;
        totals[3] += repeated;
        writeln!(
            log,
            "{}\t{}\t{}\t{}\t{unique}\t{plan}\t{blocks}\t{repeated}",
            t.name,
            t.kind,
            t.rows,
            data.len()
        )
        .unwrap();
    }
    fs::write(out.join(format!("{label}-reuse.tsv")), log).unwrap();
    println!("{label} | row savings estimate with map {:.2}% of matrix bytes | aligned duplicate body codes {}/{}",100.*(totals[0]-totals[1]) as f64/totals[0] as f64,totals[3],totals[2]);
}
