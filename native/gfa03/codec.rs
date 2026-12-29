// Row stripes: 16 headers followed by 8 groups. Each packed mask byte
// selects two input quartets. Runs are self-delimiting via mask intersections.
pub const WIDTH: usize = 6656;
pub const BLOCKS: usize = WIDTH / 256;
pub const ROW: usize = 144 * BLOCKS;
pub const LANES: usize = 16;
pub const STRIPE: usize = ROW * LANES;

pub fn code(row: &[u8], j: usize, k: usize) -> u8 {
    (row[16 + 32 * (j / 2) + k] >> (4 * (j % 2))) & 15
}
fn center(q: &[u8; 32]) -> u8 {
    let mut counts = [0; 22];
    for &v in q {
        counts[v as usize + 3] += 1;
    }
    let mut score: i32 = counts[..7].iter().sum();
    let mut best = score;
    let mut result = 0;
    for c in 1..16 {
        score += counts[c + 6] - counts[c - 1];
        if score > best {
            best = score;
            result = c;
        }
    }
    result as u8
}
pub fn nibble(b: &[u8], i: usize) -> u8 {
    (b[i / 2] >> (4 * (i % 2))) & 15
}
fn push_nibble(out: &mut Vec<u8>, v: u8, i: usize) {
    if i % 2 == 0 {
        out.push(v)
    } else {
        *out.last_mut().unwrap() |= v << 4;
    }
}
pub fn take<'a>(s: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (a, b) = s.split_at(n);
    *s = b;
    a
}
pub fn encode<const P: usize>(src: &[u8]) -> Vec<u8> {
    assert!(P == 3 || P == 4);
    assert_eq!(src.len() % STRIPE, 0);
    let mut out = Vec::with_capacity(src.len());
    for stripe in src.chunks_exact(STRIPE) {
        for b in 0..BLOCKS {
            let rows: [&[u8]; 16] = std::array::from_fn(|r| &stripe[r * ROW + 144 * b..][..144]);
            for row in rows {
                out.extend(&row[..16]);
            }
            for j in 0..8 {
                let mut masks = [[0u8; 16]; 16];
                let mut escape = Vec::new();
                let mut qs = [[0; 32]; 16];
                for r in 0..16 {
                    let q = std::array::from_fn(|k| code(rows[r], j, k));
                    let c = if P == 3 { center(&q) } else { 0 };
                    if P == 3 {
                        push_nibble(&mut out, c, r);
                    }
                    for k in 0..32 {
                        let v = if P == 4 {
                            q[k]
                        } else {
                            let d = q[k] as i32 - c as i32;
                            if d.abs() <= 3 {
                                (d + 3) as u8
                            } else {
                                7
                            }
                        };
                        for p in 0..P {
                            masks[k / 8 * P + p][r] |= ((v >> p) & 1) << (k % 8);
                        }
                    }
                    qs[r] = q;
                }
                for m in &masks[..4 * P] {
                    out.extend(m);
                }
                if P == 3 {
                    let mut n = 0;
                    for g in 0..4 {
                        for r in 0..16 {
                            let mut bits =
                                masks[3 * g][r] & masks[3 * g + 1][r] & masks[3 * g + 2][r];
                            while bits != 0 {
                                let k = 8 * g + bits.trailing_zeros() as usize;
                                push_nibble(&mut escape, qs[r][k], n);
                                n += 1;
                                bits &= bits - 1;
                            }
                        }
                    }
                    out.extend(escape);
                }
            }
        }
    }
    out
}
// Audit with scalar code reconstruction in source order. Not timed.
pub fn audit<const P: usize>(src: &[u8], mut data: &[u8]) -> usize {
    let mut total = 0;
    for stripe in src.chunks_exact(STRIPE) {
        for b in 0..BLOCKS {
            let headers = take(&mut data, 256);
            for r in 0..16 {
                assert_eq!(&headers[16 * r..][..16], &stripe[r * ROW + b * 144..][..16]);
            }
            for j in 0..8 {
                let centers = take(&mut data, if P == 3 { 8 } else { 0 });
                let masks = take(&mut data, 64 * P);
                let mut n = 0;
                for g in 0..4 {
                    for r in 0..16 {
                        for k in 0..8 {
                            let mut v = 0;
                            for p in 0..P {
                                v |= ((masks[(g * P + p) * 16 + r] >> k) & 1) << p;
                            }
                            let decoded = if P == 4 {
                                v as i32
                            } else if v == 7 {
                                n += 1;
                                nibble(data, n - 1) as i32
                            } else {
                                nibble(centers, r) as i32 + v as i32 - 3
                            };
                            assert_eq!(
                                decoded,
                                code(&stripe[r * ROW + 144 * b..], j, 8 * g + k) as i32
                            );
                        }
                    }
                }
                take(&mut data, n.div_ceil(2));
                total += n;
            }
        }
    }
    assert!(data.is_empty());
    total
}
