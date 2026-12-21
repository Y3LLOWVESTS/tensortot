#![allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
mod gguf {
    include!("../../src/gguf.rs");
    impl Model {
        pub fn raw35(&self) -> &[u8] {
            &self.data
        }
    }
}
#[path = "../tt07/team.rs"]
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
    use std::{fmt::Write as _, fs, hint::black_box, path::Path, time::Instant};
    include!("recipe.rs");
    include!("encode.rs");
    include!("palette.rs");
    include!("avx2.rs");
    include!("adapter.rs");
    include!("audit.rs");
    include!("trial.rs");
    #[cfg(test)]
    include!("checks.rs");
}
fn main() {
    use std::path::Path;
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 5, "Run bash scripts/tt35.sh micro");
    let out = Path::new(&a[2]).to_path_buf();
    std::panic::set_hook(Box::new(move |e| {
        let msg = format!("{e}");
        let _ = std::fs::write(out.join("failure.txt"), &msg);
        eprintln!("TT35 stopped. {msg}");
    }));
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    vision::verify();
    model::run35(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]), &a[4]);
}
