// Fixed windows retain GFA12's suffix rule. The original FFI stays capped at 24.
include!("../gfa12/draft.rs");

// Choose a continuation from committed history only. Rank candidates by
// longest suffix first, then number of occurrences, then recency.
fn adaptive(h: &[i32], out: &mut [i32], last_reject: usize) -> usize {
    let n = h.len();
    out[0] = h[n - 1];
    if n < 2 || out.len() == 1 {
        return 1;
    }
    for k in (1..=24.min(n - 1)).rev() {
        let mut votes: Vec<(i32, usize, usize)> = Vec::new();
        for i in 0..n - k {
            if h[i..i + k] != h[n - k..] {
                continue;
            }
            let next = h[i + k];
            if let Some(entry) = votes.iter_mut().find(|r| r.0 == next) {
                entry.1 += 1;
                entry.2 = i + k;
            } else {
                votes.push((next, 1, i + k));
            }
        }
        if votes.is_empty() {
            continue;
        }
        let &(_, count, start) = votes.iter().max_by_key(|r| (r.1, r.2)).unwrap();
        let cycle = &h[start..];
        let periodic = k >= 3 * cycle.len() && votes.len() == 1;
        let mut width = match (k, periodic) {
            (16.., true) => 256,
            (8.., true) => 128,
            (6.., _) if votes.len() == 1 => 64,
            (3.., _) if votes.len() == 1 => 16,
            (2.., _) if count > 1 || votes.len() == 1 => 4,
            _ if count >= 2 => 2,
            _ => 1,
        };
        if !periodic {
            width = width.min(1 + cycle.len());
        }
        if last_reject != 0 {
            width = width.min(if last_reject == 1 { 1 } else { last_reject * 2 });
        }
        width = width.min(out.len());
        for j in 1..width {
            out[j] = cycle[(j - 1) % cycle.len()];
        }
        return width;
    }
    1
}

/// # Safety
/// The caller owns distinct live history and output buffers of n and cap IDs.
#[no_mangle]
pub unsafe extern "C" fn next_plan(
    history: *const i32, n: usize, dst: *mut i32, cap: usize,
    dynamic: i32, last_reject: usize,
) -> usize {
    if history.is_null() || dst.is_null() || !(1..=512).contains(&n)
        || !(1..=256).contains(&cap) || last_reject > 256 {
        return 0;
    }
    let h = std::slice::from_raw_parts(history, n);
    let out = std::slice::from_raw_parts_mut(dst, cap);
    if dynamic != 0 { adaptive(h, out, last_reject) } else { proposal(h, out) }
}

#[test]
fn width_and_backoff() {
    let h = [1, 2, 3, 4].repeat(5);
    let mut p = [0; 256];
    assert_eq!(adaptive(&h, &mut p, 0), 256);
    assert_eq!(&p[..6], &[4, 1, 2, 3, 4, 1]);
    assert_eq!(adaptive(&h, &mut p, 1), 1);
    assert_eq!(adaptive(&h, &mut p[..7], 0), 7);
    assert_eq!(adaptive(&[1, 2, 3], &mut p, 0), 1);
}
