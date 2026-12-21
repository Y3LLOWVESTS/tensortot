#[test]
fn synthetic40() {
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

    let p = Plan {
        layers: [1, 2, 0, 2, 1, 2],
        tags: true,
        prefill: true,
        head: true,
    };
    for layer in &net.0.layers {
        prepared_check(
            layer,
            &std::array::from_fn(|j| if j < 32 { 0. } else { (j % 13) as f32 - 6. }),
        );
    }
    let tok: Vec<_> = (0..19).map(|i| i / 2 % 3).collect();
    let mut a = Cache::new();
    let mut b = Live::new();
    let mut c = Live::new();
    net.start40(&tok[..17], &mut c, &first, &p);
    for (j, &token) in tok.iter().enumerate() {
        let y = net.digits33::<3>(token, &mut a, &first);
        let z = net.flow40(token, &mut b, &first, &p);
        close40(&y, &z, "synthetic", 5, j);
        b.compare(&first, &a, j);
        if j >= 17 {
            let v = net.flow40(token, &mut c, &first, &p);
            close40(&y, &v, "prefill", 5, j);
        }
        c.compare(&first, &a, j);
    }
    assert_eq!(b.hits(), 6);
    assert_eq!(c.hits(), 6);
    let mut reset = Live::new();
    net.start40(&[2, 2, 0, 1, 1], &mut reset, &first, &p);
    let mut gold = Cache::new();
    for (t, &id) in [2, 2, 0, 1, 1].iter().enumerate() {
        net.digits33::<3>(id, &mut gold, &first);
        reset.compare(&first, &gold, t)
    }
    assert_eq!(reset.hits(), 2);
    crate::head::synthetic_head();
    crate::team::set(false);
}
