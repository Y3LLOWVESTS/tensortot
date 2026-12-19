#![allow(dead_code)]
#[path = "../../../src/blocks.rs"]
mod blocks;
#[path = "../../../src/gguf.rs"]
mod gguf;
mod paths;
#[path = "../../../src/vision.rs"]
mod vision;
mod model {
    include!("../baseline/model.rs");
    include!("fused.rs");
    include!("panel.rs");
    include!("expanded.rs");
}
mod head {
    include!("../baseline/projection.rs");
    include!("packed.rs");
    include!("joint.rs");
}
include!("shared.rs");
use head::{Head, Packed};
use model::{Cache, Fused, State, VOC};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};
mod exact;
mod field;
mod transfer;
fn best(s: &[f32]) -> usize {
    let mut id = 0;
    for i in 1..s.len() {
        if s[i] > s[id] {
            id = i
        }
    }
    id
}
fn refs(name: &str) -> Vec<usize> {
    let raw = fs::read_to_string(format!("native/tt04/baseline/{name}.ids")).unwrap();
    let ids: Vec<_> = raw
        .trim()
        .trim_matches(['[', ']'])
        .split(',')
        .map(|i| i.trim().parse().unwrap())
        .collect();
    assert_eq!(ids.len(), LIMIT);
    ids
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let out = Path::new(&a[2]);
    let tiny = Path::new(&a[1]);
    let m = gguf::Model::open(tiny).unwrap();
    let mut head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    let d = Fused::new(&m);
    vision::verify();
    match a[3].as_str() {
        "all" | "exact" | "field" => {}
        _ => panic!("expected all, exact or field"),
    }
    if a[3] != "field" {
        exact::run(&m, &d, &mut h, &mut head, out);
    }
    if a[3] != "exact" {
        let bytes = fs::read(tiny).unwrap();
        field::run(&d, &mut h, &model::vocab(&bytes), out);
    }
    if a[3] == "all" {
        transfer::scan(&m, "tiny", out);
        if let Some(file) = a.get(4) {
            transfer::scan(&gguf::Model::open(Path::new(file)).unwrap(), "smol", out);
        }
    }
}
