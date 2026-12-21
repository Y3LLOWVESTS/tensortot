// Self-contained synthetic fixtures. No model, prompts, cache or timing.
mod checks34 {
    use super::*;
    fn exercise<const M: usize>() {
        let mut w = Matrix {
            data: vec![0; 32 * 9 * 16],
            scales: vec![1.; 32 * 9],
        };
        let mut z = 0x8732cdu32;
        for b in &mut w.data {
            z = z.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (z >> 23) as u8;
        }
        for (i, s) in w.scales.iter_mut().enumerate() {
            *s = ((i * 23 % 31) as f32 - 15.) / 1024.;
        }
        let mut x = Digits::default();
        x.high.q = [i32::from_ne_bytes([128; 4]); 8];
        x.low.q = [i32::from_ne_bytes([127; 4]); 8];
        x.tail.q = std::array::from_fn(|i| i32::from_ne_bytes([i as u8, 128, 119, 255 - i as u8]));
        // All 256 anchor/peer combinations, including both carry extremes.
        // Vary other rows and columns independently in the remaining tiles.
        for pair in 0..256u16 {
            let a = (pair / 16) as u8;
            let b = (pair % 16) as u8;
            for k in 0..4 {
                w.data[k * 32..k * 32 + 4].fill(a * 17);
                w.data[k * 32 + 16..k * 32 + 20].fill(b * 17);
            }
            let map = Map34::build(&w, D, M);
            unsafe {
                let ans = integer34::<M>(map.data.as_ptr(), &input34::<M>(x));
                for (c, y) in [&x.high, &x.low, &x.tail].into_iter().zip(ans) {
                    let got = std::mem::transmute::<__m256i, [i32; 8]>(y);
                    for r in 0..8 {
                        let expected: i32 = (0..32)
                            .map(|j| {
                                let v = w.data[(j % 16) / 4 * 32 + r * 4 + j % 4];
                                let w = if j < 16 { v & 15 } else { v >> 4 };
                                (w as i32 - 8) * i32::from(c.q[j / 4].to_ne_bytes()[j % 4] as i8)
                            })
                            .sum();
                        assert_eq!(got[r], expected, "mode {M} pair {pair} lane {r}");
                    }
                }
            }
        }
        let map = Map34::build(&w, D, M);
        map.audit(&w, M);
        for x in [
            [0.; D],
            std::array::from_fn(|j| ((((j * 53 + 7) % 143) as f32) - 70.) / 17.),
        ] {
            let y = map.project::<M, 9, 32, false>(&w.scales, &x);
            let control = tandem::<3, 32>(&w, &x);
            assert_eq!(y.map(f32::to_bits), control.map(f32::to_bits));
        }
    }
    #[test]
    fn encoded_integer_and_scaled_products() {
        exercise::<1>();
        exercise::<2>();
        exercise::<3>();
    }

    #[test]
    fn gated_and_down_projections() {
        let fixture = |cols, rows| {
            let n: usize = cols / 32 * rows;
            Matrix {
                data: (0..16 * n)
                    .map(|i| (i * 773 + i / 7 + i / 32) as u8)
                    .collect(),
                scales: (0..n).map(|i| ((i % 19) as f32 - 9.) / 2048.).collect(),
            }
        };
        let gate = fixture(D, 2 * F);
        let down = fixture(F, D);
        let x = std::array::from_fn(|j| (((j * 31 + 3) % 67) as f32 - 33.) / 26.);
        let h = paired_gate::<3>(&gate, &x);
        let y = tandem::<3, D>(&down, &h);
        fn check<const M: usize>(g: &Matrix, d: &Matrix, x: &State, h: &[f32; F], y: &State) {
            let gh = Map34::build(g, D, M).project::<M, 9, F, true>(&g.scales, x);
            let gy = Map34::build(d, F, M).project::<M, 24, D, false>(&d.scales, &gh);
            assert_eq!(h.map(f32::to_bits), gh.map(f32::to_bits));
            assert_eq!(y.map(f32::to_bits), gy.map(f32::to_bits));
        }
        check::<1>(&gate, &down, &x, &h, &y);
        check::<2>(&gate, &down, &x, &h, &y);
        check::<3>(&gate, &down, &x, &h, &y);
    }
}

#[test]
fn carry_and_six_layer_writes34() {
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
    let programs: Vec<_> = (1..=3)
        .map(|i| {
            let mut p = Program34::encode(&net, i);
            p.check(&net);
            p
        })
        .collect();
    let mut hist = History34::default();
    let mut c: [Cache; 4] = std::array::from_fn(|_| Cache::new());
    for step in 0..16 {
        let t = (step / 2) % 3;
        let y = net.digits33::<3>(t, &mut c[0], &first);
        assert!(y.iter().all(|v| v.is_finite()));
        let vs = [
            programs[0].step::<1, false>(&net, t, &mut c[1], &first, None),
            programs[1].step::<2, true>(&net, t, &mut c[2], &first, Some(&mut hist)),
            programs[2].step::<3, false>(&net, t, &mut c[3], &first, None),
        ];
        for (j, p) in vs.iter().enumerate() {
            assert_eq!(p.map(f32::to_bits), y.map(f32::to_bits));
            Fused::compare_cache(&c[0], &c[1 + j]);
        }
    }
    crate::team::set(false);
    assert!(hist.checked > 0 && hist.table_hits > 0);
    assert_eq!(hist.report().lines().count(), 1 + 24 * 3);
}
