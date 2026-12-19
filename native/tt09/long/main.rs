#![allow(dead_code)]
#[path = "../../../src/blocks.rs"]
mod blocks;
#[path = "../../../src/gguf.rs"]
mod gguf;
#[path = "../../../src/vision.rs"]
mod vision;
mod model {
    include!("../../tt04/baseline/model.rs");
    include!("../../tt04/src/fused.rs");
    include!("../../tt04/src/panel.rs");
    include!("../../tt06/kernels.rs");
    include!("../../tt06/lookup.rs");
    include!("../../tt07/body.rs");
}
mod standard {
    include!("../../tt04/src/shared.rs");
    pub const FIXTURES: [(&str, &[usize]); 3] = CASES;
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
#[path = "../../tt07/team.rs"]
mod team;
use std::{env, path::Path};
use team::split;
fn best(x: &[f32]) -> usize {
    let mut id = 0;
    for i in 1..x.len() {
        if x[i] > x[id] {
            id = i;
        }
    }
    id
}
struct Case {
    label: String,
    set: &'static str,
    p: Vec<usize>,
    limit: usize,
}
#[path = "../field.rs"]
mod field;
#[path = "../trial.rs"]
mod trial;
use trial::{Ledger, Trial};
mod smol {
    include!("../../tt07/smol.rs");
    include!("../compact.rs");
    include!("group.rs");
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let mut book = Ledger::new();
    smol::long(Path::new(&a[1]), &mut book);
    book.save(Path::new(&a[2]));
}
