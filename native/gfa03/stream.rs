// Temporary sequential payloads. Unlink immediately after creation so
// the OS reclaims the bytes on close, including after unwinding.
use super::*;
use std::os::fd::AsRawFd;
fn stage(dir: &Path, src: &Pair) -> File {
    let path = dir.join("staging.tmp");
    let mut f = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    fs::remove_file(&path).unwrap();
    for matrix in src {
        f.write_all(matrix).unwrap();
    }
    f.sync_data().unwrap();
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    assert_ne!(
        unsafe { fcntl(f.as_raw_fd(), 48, 1i32) },
        -1,
        "F_NOCACHE failed"
    );
    f
}
pub fn measure(case: &Case, dir: &Path, x: &[i8], gold: &[f32]) -> [[u128; PASSES]; 4] {
    let mut files = [
        stage(dir, &case.raw),
        stage(dir, &case.four),
        stage(dir, &case.three),
    ];
    let alloc = |p: &Pair| p.each_ref().map(|v| vec![0; v.len()]);
    let mut buf = Case {
        raw: alloc(&case.raw),
        four: alloc(&case.four),
        three: alloc(&case.three),
    };
    let mut y = vec![0.; gold.len()];
    let mut times = [[0; PASSES]; 4];
    // One untimed read and computation per arm before the four passes.
    for pass in 0..=PASSES {
        for id in [0, 1, 3, 2].map(|k| (k + pass) % 4) {
            let f = &mut files[id.min(2)];
            let dst = match id {
                0 => &mut buf.raw,
                1 => &mut buf.four,
                _ => &mut buf.three,
            };
            let now = Instant::now();
            f.rewind().unwrap();
            for matrix in dst {
                f.read_exact(matrix).unwrap();
            }
            buf.run::<false>(id, x, &mut y);
            let elapsed = now.elapsed().as_nanos();
            if pass > 0 {
                times[id][pass - 1] = elapsed;
            }
            check(gold, &y);
        }
    }
    times
}
