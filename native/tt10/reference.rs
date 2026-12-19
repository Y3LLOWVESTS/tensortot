#![allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
#[path = "../../src/gguf.rs"]
mod gguf;
#[path = "../../src/vision.rs"]
mod vision;
mod model {
    include!("../tt04/baseline/model.rs");
    include!("../tt04/src/fused.rs");
    include!("../tt04/src/panel.rs");
    include!("../tt06/kernels.rs");
    include!("../tt06/lookup.rs");
    include!("../tt07/body.rs");
}
mod standard {
    include!("../tt04/src/shared.rs");
    pub const FIXTURES: [(&str, &[usize]); 3] = CASES;
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
#[path = "../tt07/team.rs"]
mod team;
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
mod gg;
use std::{env, path::Path, time::Instant};
mod common;
fn main() {
    let args: Vec<_> = env::args().collect();
    let out = Path::new(&args[4]);
    let api = gg::Api::new(&args[1]);
    let jobs = common::jobs();
    let mut results = vec![];
    for (target, path) in [("tiny", &args[2]), ("smol", &args[3])] {
        if path == "-" {
            continue;
        }
        let m = gguf::Model::open(Path::new(path)).unwrap();
        let net = gg::Net::new(&m, &api, target == "tiny");
        for j in jobs.iter().filter(|j| j.model == target) {
            for half in [true, false] {
                let mut kv = net.fresh();
                team::set(true);
                for &u in &j.prompt[..j.prompt.len() - 1] {
                    net.step(u, &mut kv, half, false);
                }
                let mut t = *j.prompt.last().unwrap();
                let mut ids = Vec::with_capacity(j.cap);
                let start = Instant::now();
                for _ in 0..j.cap {
                    let z = net.step(t, &mut kv, half, true);
                    t = best(&z);
                    ids.push(t);
                    if t == 2 {
                        break;
                    }
                }
                let ns = start.elapsed().as_nanos();
                team::set(false);
                results.push((j, if half { "RawHalf" } else { "RawFloat" }, ids, ns));
            }
        }
    }
    common::save(out, "native", &results);
}
