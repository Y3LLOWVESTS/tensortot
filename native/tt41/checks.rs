#[test]
fn synthetic41() {
    // Manufactured data, no checkpoint or teacher. Exercise both sides of
    // the first-row table and the serial / split attention boundary.
    let mut seed = 0x4672u32;
    let mut matrix = |cols: usize, rows: usize| {
        let n = cols / 32 * rows;
        Matrix {
            data: (0..n * 16)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect(),
            scales: (0..n).map(|j| (j as i32 % 17 - 8) as f32 / 4096.).collect(),
        }
    };
    let layers = (0..L)
        .map(|_| Layer {
            q: matrix(D, 3 * D),
            k: matrix(D, 0),
            v: matrix(D, 0),
            o: matrix(D, D),
            an: [1.; D],
            gate: matrix(D, 2 * F),
            up: matrix(D, 0),
            down: matrix(F, D),
            fnorm: [1.; D],
        })
        .collect();
    let mut e = [0u8; 3 * 162];
    for (j, a) in e.chunks_exact_mut(18).enumerate() {
        a[1] = 0x28;
        for (i, b) in a[2..].iter_mut().enumerate() {
            *b = (i * 13 + j * 29) as u8;
        }
    }
    let net = Fused(Decoder {
        embedding: &e,
        layers,
        output: [1.; D],
        rot: vec![[(0., 1.); H / 2]; MAX],
    });
    crate::team::set(true);
    let first = First::new(&net, &[1]);

    let bank = Bank41::new(&net);
    let mut a = Cache::new();
    let mut b = Live::new();
    let mut c = Live::new();
    let plan = Route41::ring();
    let mut carry = plan;
    carry.q = [2; L];
    carry.o = [2; L];
    carry.ff = [2; L];
    for (t, id) in (0..19).map(|i| i / 2 % 3).enumerate() {
        let exact = net.digits33::<3>(id, &mut a, &first);
        let ring = net.step41(&bank, id, &mut b, &first, &plan);
        close40(&exact, &ring, "ring", 5, t);
        b.compare(&first, &a, t);
        let y = net.step41(&bank, id, &mut c, &first, &carry);
        assert!(y.iter().all(|v| v.is_finite()));
    }
    let mut wide = plan;
    wide.ff = [3; L];
    let mut k = Live::new();
    for id in [1, 2, 2] {
        assert!(net
            .step41(&bank, id, &mut k, &first, &wide)
            .iter()
            .all(|v| v.is_finite()))
    }
    // Test the only positive endpoint outside signed i16, the negative
    // endpoint, mixed digits and a direct 16-bit field against scalar sums.
    unsafe {
        for words in [
            [[-128i8; 32]; 3],
            [[127i8; 32]; 3],
            std::array::from_fn(|j| std::array::from_fn(|i| ((i * 29 + j * 71) % 256) as u8 as i8)),
            [[0i8; 32]; 3],
        ] {
            let code = |j: usize| Code {
                q: std::array::from_fn(|k| {
                    i32::from_le_bytes(
                        words[j][4 * k..4 * k + 4]
                            .try_into()
                            .map(|v: [i8; 4]| v.map(|b| b as u8))
                            .unwrap(),
                    )
                }),
                bias: words[j].iter().map(|&v| 8 * v as i32).sum(),
            };
            let d = Ink41::from_digits::<1>(Digits {
                high: code(0),
                low: code(1),
                tail: code(2),
                scale: 1.,
            });
            let weights: [[u8; 32]; 16] = std::array::from_fn(|r| {
                std::array::from_fn(|k| {
                    if r == 0 {
                        0
                    } else if r == 1 {
                        15
                    } else {
                        ((r * 19 + k * 7) % 16) as u8
                    }
                })
            });
            let tile = Tile41(std::array::from_fn(|j| {
                std::array::from_fn(|k| {
                    weights[k / 2][2 * j + k % 2] | weights[k / 2][16 + 2 * j + k % 2] << 4
                })
            }));
            let got = ring3(&tile, &d);
            for j in 0..3 {
                let rows: [i32; 16] = std::mem::transmute([
                    lift41::<false>(got[j], d.bias[j]),
                    lift41::<true>(got[j], d.bias[j]),
                ]);
                for r in 0..16 {
                    let q: i32 = weights[r]
                        .iter()
                        .zip(words[j])
                        .map(|(&w, x)| (w as i32 - 8) * x as i32)
                        .sum();
                    assert_eq!(rows[r], q, "ring digit {j} row {r}")
                }
            }
            let colors: [f32; 16] = std::mem::transmute(shade_wide::<1>(&tile, &d));
            for r in 0..16 {
                let q: i64 = (0..32)
                    .map(|k| {
                        i64::from(weights[r][k] as i32 - 8)
                            * (i64::from(words[0][k]) * 64516
                                + i64::from(words[1][k]) * 254
                                + i64::from(words[2][k]))
                    })
                    .sum();
                assert!(q >= i32::MIN as i64 && q <= i32::MAX as i64);
                assert_eq!(
                    colors[r].to_bits(),
                    (q as f32 * (1. / 64516.)).to_bits(),
                    "wide radix {r}"
                )
            }
            let f: [f32; 32] = std::array::from_fn(|i| words[0][i] as f32);
            let d = Ink41::make::<2>(&f);
            let x: [i16; 32] = std::mem::transmute(d.wide);
            let colors: [f32; 16] = std::mem::transmute(shade_wide::<2>(&tile, &d));
            for r in 0..16 {
                let q: i32 = (0..32)
                    .map(|k| (weights[r][k] as i32 - 8) * i32::from(x[k]))
                    .sum();
                assert_eq!(colors[r].to_bits(), (q as f32).to_bits(), "wide16 {r}");
            }
        }
    }
    crate::head::test_ring_head41();
    crate::team::set(false);
}
