#![allow(dead_code)]
#[path = "../src/blocks.rs"]
mod blocks;
#[path = "../src/gguf.rs"]
mod gguf;
#[path = "../native/tt40/team.rs"]
mod team;
#[path = "../src/vision.rs"]
mod vision;
use team::split;
mod standard {
    include!("../native/tt40/../tt04/src/shared.rs");
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
mod model {
    include!("../native/tt40/../tt04/baseline/model.rs");
    include!("../native/tt40/../tt04/src/fused.rs");
    include!("../native/tt40/../tt06/kernels.rs");
    include!("../native/tt40/../tt06/lookup.rs");
    include!("../native/tt40/../tt07/body.rs");
    include!("../native/tt40/../tt09/attention.rs");
    include!("../native/tt40/../tt12/body/dual.rs");
    include!("../native/tt40/../tt15/body/vector.rs");
    include!("../native/tt40/../tt22/pairs.rs");
    include!("../native/tt40/three.rs");
    include!("../native/tt40/handoff.rs");
    include!("../native/tt40/context.rs");
    include!("../native/tt40/schedule.rs");
    include!("body.rs");
}
mod head {
    include!("../native/tt40/../tt04/baseline/projection.rs");
    include!("../native/tt40/../tt04/src/packed.rs");
    include!("../native/tt40/../tt04/src/joint.rs");
    include!("../native/tt40/../tt06/short.rs");
    include!("../native/tt40/../tt08/bound.rs");
    include!("../native/tt40/../tt12/head/bands.rs");
    include!("../native/tt40/head.rs");
    include!("output.rs");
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
include!("../native/tt40/cases.rs");
include!("../native/tt40/trial.rs");
fn prompts41(cache: &Path, v: &[&str]) -> Vec<Case> {
    let mut all = cases(cache, v);
    // TT40's 24 prompts remain intact. Reserve eight newly pinned starts.
    for a in &mut all {
        if a.set == "reserved" {
            a.set = "prior"
        }
    }
    let known: Vec<Vec<usize>> = fs::read_to_string(cache.join("prompts.tsv"))
        .unwrap()
        .lines()
        .map(|s| {
            s.split('\t')
                .nth(3)
                .unwrap()
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    let training: Vec<Vec<usize>> = fs::read_to_string(cache.join("teacher.tsv"))
        .unwrap()
        .lines()
        .map(|s| {
            s.split('\t')
                .next()
                .unwrap()
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    for row in include_str!("../native/tt41/reserved.tsv").lines() {
        let mut f = row.split('\t');
        let label = format!("tt41-{}", f.next().unwrap());
        let limit: usize = f.next().unwrap().parse().unwrap();
        let mut p = vec![1];
        for s in f.next().unwrap().split_whitespace() {
            p.push(if let Some(id) = s.strip_prefix('#') {
                id.parse().unwrap()
            } else {
                words(v, s)[1]
            })
        }
        assert!(f.next().is_none() && p.len() + limit <= 129 && p.iter().all(|&i| i < v.len()));
        assert!(
            !all.iter().any(|c| c.p == p)
                && !known.contains(&p)
                && !training.contains(&p)
                && !CAL.iter().any(|s| words(v, s) == p),
            "reserved overlap {label}"
        );
        all.push(Case {
            label,
            p,
            limit,
            set: "reserved",
        });
    }
    assert_eq!(all.len(), 32);
    all
}
mod pack;
mod field;
mod check;
mod apple;
include!("trial.rs");
