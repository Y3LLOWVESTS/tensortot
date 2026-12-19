mod blocks;
mod field;
mod fit;
mod gguf;
mod head;
mod vision;
use gguf::Model;
use std::{
    collections::{HashMap, HashSet},
    env, io,
    path::Path,
};

fn vocabulary(model: &Model) {
    let explicit = model.get("output.weight");
    let head = explicit
        .or_else(|| model.get("token_embd.weight"))
        .expect("missing vocabulary matrix");
    assert_eq!((head.kind, head.rank), (8, 2));
    let rows = head.data(model).chunks_exact(head.stride);
    let mut ids = HashMap::new();
    let mut unique = Vec::new();
    let mut map = Vec::new();
    for w in rows.clone() {
        let id = *ids.entry(w).or_insert_with(|| {
            unique.push(w);
            u16::try_from(unique.len() - 1).expect("too many unique rows")
        });
        map.push(id);
    }
    let z = unique.iter().map(|w| blocks::dot8(w)).collect::<Vec<_>>();
    for (w, &id) in rows.zip(&map) {
        assert_eq!(w, unique[usize::from(id)]);
        assert_eq!(blocks::dot8(w), z[usize::from(id)]);
    }
    let u = unique.len();
    println!(
        "vocab {} role={} shape={}x{} offset={} unique={} raw={} packed_plus_map={} dot_checks={}",
        head.name,
        if explicit.is_some() {
            "explicit"
        } else {
            "possible_tied"
        },
        head.rows,
        head.width,
        head.offset,
        u,
        head.rows * head.stride,
        u * head.stride + 2 * map.len(),
        map.len()
    );
}
fn investigate(model: &Model) {
    vocabulary(model);
    let (
        mut count,
        mut bytes,
        mut repeats,
        mut n,
        mut bends,
        mut identical,
        mut eligible,
        mut check,
    ) = (0, 0, 0, 0, 0, 0, 0, 0i128);
    for t in &model.tensors {
        if t.rank != 2 || !t.name.starts_with("blk.") {
            continue;
        }
        let mat = t.data(model);
        let rows = mat.chunks_exact(t.stride);
        count += 1;
        bytes += mat.len();
        repeats += t.rows - rows.clone().collect::<HashSet<_>>().len();
        if t.kind != 2 {
            continue;
        }
        let banks: Vec<_> = (0..t.width / 32).map(blocks::Bank::new).collect();
        let mut seen = vec![HashSet::new(); banks.len()];
        for r in rows {
            for (i, b) in r.chunks_exact(18).enumerate() {
                let q = blocks::codes(b);
                check += banks[i].check(b, &q);
                n += 1;
                identical += usize::from(!seen[i].insert(&b[2..]));
                let knots = q.windows(3).filter(|w| w[0] - 2 * w[1] + w[2] != 0).count();
                bends += knots;
                eligible += usize::from(2 + 1 + 1 + 1 + 2 * knots < 18);
            }
        }
    }
    println!("layers matrices={count} bytes={bytes} repeat_rows={repeats}");
    if n > 0 {
        println!("q4_0 blocks={n} mask_checks={n} dyadic_sum={check} same_col_code_repeats={identical} knots={bends}/{} sparse_winners={eligible}",30*n);
        for (layer, name, begin, end) in [
            (0, "gate0_dev", 0, 8),
            (0, "gate0_check", 8, 16),
            (5, "gate5", 0, 768),
        ] {
            let t = model.get(&format!("blk.{layer}.ffn_gate.weight")).unwrap();
            assert_eq!((t.kind, t.width, t.rows), (2, 288, 768));
            fit::run(
                name,
                &t.data(model)[begin * t.stride..end * t.stride],
                t.stride,
                end - begin,
            );
        }
    }
}
fn main() -> io::Result<()> {
    vision::verify();
    field::verify();
    let mut args = env::args_os().skip(1);
    let Some(first) = args.next() else {
        return Ok(());
    };
    if first == "--field" {
        field::time();
        return Ok(());
    }
    if first == "--head" {
        let p = args.next().expect("pass TinyStories path");
        head::time(&Model::open(Path::new(&p))?);
        return Ok(());
    }
    let second = args.next().expect("pass both frozen models");
    investigate(&Model::open(Path::new(&first))?);
    investigate(&Model::open(Path::new(&second))?);
    if let Some(window) = args.next() {
        let data = std::fs::read(window)?;
        assert_eq!(data.len(), 262116);
        fit::run("smol_gate0_window", &data, 324, 768);
    }
    Ok(())
}
