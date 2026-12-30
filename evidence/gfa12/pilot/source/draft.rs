// Deterministic suffix proposal. Only committed token IDs enter the predictor.
fn proposal(history: &[i32], out: &mut [i32]) -> usize {
    let n = history.len();
    out[0] = history[n - 1];
    for k in (2..=12.min(n - 1)).rev() {
        for i in (0..n - k).rev() {
            if history[i..i + k] == history[n - k..] {
                let cycle = &history[i + k..];
                for j in 1..out.len() {
                    out[j] = cycle[(j - 1) % cycle.len()];
                }
                return out.len();
            }
        }
    }
    1
}

/// # Safety
/// Both slices are nonoverlapping, valid for n and width i32 elements, respectively.
#[no_mangle]
pub unsafe extern "C" fn t12_propose(
    h: *const i32,
    n: usize,
    dst: *mut i32,
    width: usize,
) -> usize {
    if n == 0 || width == 0 || width > 24 || h.is_null() || dst.is_null() {
        return 0;
    }
    proposal(
        std::slice::from_raw_parts(h, n),
        std::slice::from_raw_parts_mut(dst, width),
    )
}
#[test]
fn prefix_only() {
    let mut buf = [0; 8];
    assert_eq!(proposal(&[1, 2, 3, 1, 2, 3], &mut buf), 8);
    assert_eq!(buf, [3, 1, 2, 3, 1, 2, 3, 1]);
    assert_eq!(proposal(&[1, 2, 3], &mut buf), 1);
}
