#![allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
#[path = "../../src/gguf.rs"]
mod gguf;
mod team;
#[path = "../../src/vision.rs"]
mod vision;
use team::split;
mod standard {
    include!("../tt04/src/shared.rs");
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
mod model {
    include!("../tt04/baseline/model.rs");
    include!("../tt04/src/fused.rs");
    include!("../tt06/kernels.rs");
    include!("../tt06/lookup.rs");
    include!("../tt07/body.rs");
    include!("../tt09/attention.rs");
    include!("../tt12/body/dual.rs");
    include!("../tt15/body/vector.rs");
    include!("../tt22/pairs.rs");
    include!("three.rs");
    include!("handoff.rs");
    include!("context.rs");
    include!("schedule.rs");
    #[cfg(test)]
    include!("checks.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("../tt06/short.rs");
    include!("../tt08/bound.rs");
    include!("../tt12/head/bands.rs");
    include!("head.rs");
}
use head::{Bands, Envelope, Head, Packed, Short};
use model::{Cache, First, Fused, Live, Plan, State, Stripes, Table};
use std::{fmt::Write as _, fs, hint::black_box, path::Path, time::Instant};
fn best(x: &[f32]) -> usize {
    let mut id = 0;
    for i in 1..x.len() {
        if x[i] > x[id] {
            id = i
        }
    }
    id
}
include!("cases.rs");
include!("trial.rs");
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4, "Use bash scripts/tt40.sh micro");
    let dir = Path::new(&args[2]).to_owned();
    std::panic::set_hook(Box::new(move |e| {
        let s = format!("{e}");
        let _ = fs::write(dir.join("failure.txt"), &s);
        eprintln!("TT40 stopped. {s}");
    }));
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    vision::verify();
    run40(
        Path::new(&args[1]),
        Path::new(&args[2]),
        Path::new(&args[3]),
    );
}
