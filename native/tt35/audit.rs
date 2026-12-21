#[derive(Default)]
struct Eligibility35 {
    quartets: [usize; 3],
    blocks: [usize; 3],
    together: usize,
}
impl Eligibility35 {
    fn add(&mut self, d: &Input35) {
        for x in d {
            let mut all = true;
            for (j, c) in [&x.high, &x.low, &x.tail].into_iter().enumerate() {
                let n =
                    c.q.iter()
                        .filter(|word| {
                            word.to_le_bytes()
                                .iter()
                                .map(|v| i32::from(*v as i8).abs())
                                .sum::<i32>()
                                <= 255
                        })
                        .count();
                self.quartets[j] += n;
                self.blocks[j] += usize::from(n == 8);
                all &= n == 8;
            }
            self.together += usize::from(all);
        }
    }
}
fn audit_tables35<const B: usize>(d: &Input35) -> Tables35<B> {
    let t = build35::<B, false>(d);
    let gray = build35::<B, true>(d);
    for (b, block) in d.iter().enumerate() {
        for (c, channel) in [&block.high, &block.low, &block.tail]
            .into_iter()
            .enumerate()
        {
            let mut total = 0;
            for (g, word) in channel.q.iter().enumerate() {
                let x = word.to_le_bytes().map(|v| v as i8);
                let s = x.iter().map(|v| i16::from(*v)).sum::<i16>();
                total += i32::from(15 * (s & 1) - s);
                let p = &t[b].entries[g][c];
                assert_eq!(
                    p.0, gray[b].entries[g][c].0,
                    "Gray builder block {b} quartet {g} digit {c}"
                );
                let pair = unsafe { read_ink35(p) };
                let bytes = unsafe { std::mem::transmute::<[__m128i; 2], [[u8; 16]; 2]>(pair) };
                for m in 0..16 {
                    let target = direct35(x, m);
                    let slot = slot35(m as u8) as usize;
                    let got = i16::from_le_bytes([bytes[0][slot], bytes[1][slot]]);
                    assert_eq!(
                        2 * got + (s & 1),
                        target,
                        "mask {m} block {b} quartet {g} digit {c}"
                    );
                    assert_eq!(target, -direct35(x, 15 - m));
                    if m > 0 {
                        let prev = m - 1;
                        assert_eq!(((m ^ (m >> 1)) ^ (prev ^ (prev >> 1))).count_ones(), 1);
                    }
                }
            }
            assert_eq!(total % 2, 0);
            assert_eq!(t[b].offset[c], total / 2);
        }
    }
    t
}
// Scalar dots use TT06's packed source in an independent traversal.
fn scalar35(w: &Matrix, row: usize, b: usize, c: &Code) -> i32 {
    let base = ((row / 8) * B35 + b) * 128 + 4 * (row % 8);
    let mut sum = 0;
    for k in 0..8 {
        let x = c.q[k].to_le_bytes();
        for col in 0..4 {
            let byte = w.data[base + 32 * (k % 4) + col];
            let q = if k < 4 { byte & 15 } else { byte >> 4 };
            sum += (i32::from(q) - 8) * i32::from(x[col] as i8);
        }
    }
    sum
}
fn integer_rows35<const B: usize>(codes: &Codes35, p: &Table35<B>) -> [[i32; 16]; 3] {
    unsafe {
        let z = integer35(codes, p);
        std::array::from_fn(|d| {
            let a = widen35::<false>(z[d], p.offset[d]);
            let b = widen35::<true>(z[d], p.offset[d]);
            std::mem::transmute::<[__m256i; 2], [i32; 16]>([a, b])
        })
    }
}
fn raw_sums35<const B: usize>(v: View35, t: &Tables35<B>) -> [f32; 2 * F] {
    let mut a = [0.; 2 * F];
    for row in (0..2 * F).step_by(16) {
        let stripe = (row % F) / 32;
        unsafe {
            let r = stripe35(v, t, stripe, (row % 32) / 16, row / F);
            _mm256_storeu_ps(a.as_mut_ptr().add(row), r[0]);
            _mm256_storeu_ps(a.as_mut_ptr().add(row + 8), r[1]);
        }
    }
    a
}
fn bits35(a: &[f32], b: &[f32], kind: &str, pos: usize) {
    assert_eq!(a.len(), b.len());
    if let Some(j) = a
        .iter()
        .zip(b)
        .position(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits())
    {
        panic!(
            "{kind} fixture {pos} row {j} expected {:08x} got {:08x}",
            a[j].to_bits(),
            b[j].to_bits()
        );
    }
}
fn audit35(
    w: &Matrix,
    prog: &Program35,
    x: &State,
    pos: usize,
    stats: &mut Eligibility35,
) -> [f32; F] {
    let v = prog.view();
    let d = inputs35(x);
    stats.add(&d);
    let full = audit_tables35::<32>(&d);
    let half = audit_tables35::<16>(&d);
    for row in (0..2 * F).step_by(16) {
        for (b, block) in d.iter().enumerate() {
            let i = tile35(row, b);
            let codes = &v.words[i][row % 32 / 16];
            let a = integer_rows35(codes, &full[b]);
            let h = integer_rows35(codes, &half[b]);
            for (j, c) in [&block.high, &block.low, &block.tail]
                .into_iter()
                .enumerate()
            {
                for lane in 0..16 {
                    let r = row + lane;
                    let refval = scalar35(w, r, b, c);
                    assert_eq!(
                        [a[j][lane], h[j][lane]],
                        [refval; 2],
                        "dot fixture {pos} row {r} block {b} digit {j}"
                    );
                }
            }
        }
    }
    let gold = tandem::<3, { 2 * F }>(w, x);
    bits35(&gold, &raw_sums35(v, &full), "Full16 projection", pos);
    bits35(&gold, &raw_sums35(v, &half), "Half8 projection", pos);
    let y = three35(w, x);
    bits35(&y, &apply35(v, &full), "Full16 gated", pos);
    bits35(&y, &apply35(v, &half), "Half8 gated", pos);
    y
}
fn extreme35() {
    // A single deterministic 16-row fixture includes an exact +32768
    // response, both signs, odd quartet sums and all-zero coordinates.
    let make = |f: fn(usize) -> i8| {
        let values: [i8; 32] = std::array::from_fn(f);
        Code {
            q: std::array::from_fn(|k| {
                i32::from_le_bytes(std::array::from_fn(|j| values[4 * k + j] as u8))
            }),
            bias: 8 * values.iter().map(|&v| i32::from(v)).sum::<i32>(),
        }
    };
    let d = [Digits {
        high: make(|_| -128),
        low: make(|_| 127),
        tail: make(|k| [-128, 127, 0, 0, 1, -1, 127, -128][k % 8]),
        scale: 1.,
    }; B35];
    let a = audit_tables35::<32>(&d);
    let b = audit_tables35::<16>(&d);
    let mut w = Codes35([[0; 32]; 8]);
    let mut gold = [[0i32; 16]; 3];
    for g in 0..8 {
        for lane in 0..16 {
            let q = std::array::from_fn(|k| match lane {
                0 => 0,
                1 => 15,
                _ => ((11 * lane + 5 * k + 7 * g) % 16) as u8,
            });
            let m = masks35(q).map(slot35);
            w.0[g][lane * 2] = m[0] + 16 * m[1];
            w.0[g][lane * 2 + 1] = m[2] + 16 * m[3];
            for (j, c) in [&d[0].high, &d[0].low, &d[0].tail].into_iter().enumerate() {
                for (k, x) in c.q[g].to_le_bytes().into_iter().enumerate() {
                    gold[j][lane] += (i32::from(q[k]) - 8) * i32::from(x as i8);
                }
            }
        }
    }
    assert_eq!(gold[0][0], 32768);
    assert_eq!(integer_rows35(&w, &a[0]), gold);
    assert_eq!(integer_rows35(&w, &b[0]), gold);
}
