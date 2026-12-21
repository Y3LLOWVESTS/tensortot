#[test]
fn synthetic35() {
    extreme35();
    let mut seed = 12345678u32;
    let mut data = vec![];
    let mut scales = vec![];
    for i in 0..2 * F * B35 {
        let exp = (if i % 103 == 0 {
            0
        } else {
            0x1800 + (i % 1024) as u16
        }) | if i % 3 == 1 { 0x8000 } else { 0 };
        let s = exp.to_le_bytes();
        data.extend_from_slice(&s);
        scales.push(scale(&s));
        for _ in 0..16 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 24) as u8);
        }
    }
    let raw = Matrix { data, scales };
    let plan = Program35::compile(&raw, MODEL35);
    plan.verify(&raw);
    let mut packed = Matrix {
        data: vec![0; 2 * F * B35 * 16],
        scales: vec![0.; 2 * F * B35],
    };
    for (i, source) in raw.data.chunks_exact(18).enumerate() {
        let r = i / B35;
        let t = r / 8 * B35 + i % B35;
        packed.scales[t * 8 + r % 8] = raw.scales[i];
        for j in 0..16 {
            packed.data[t * 128 + (j / 4) * 32 + (r % 8) * 4 + j % 4] = source[j + 2];
        }
    }
    crate::team::set(true);
    let mut stats = Eligibility35::default();
    let x = std::array::from_fn(|k| {
        if k < 32 {
            0.
        } else {
            ((k * 131 % 241) as f32 - 120.) / 256.
        }
    });
    let y = audit35(&packed, &plan, &x, 0, &mut stats);
    assert!(y.iter().any(|v| v.abs() > 1e-6));
    for i in 1..=2 {
        for b in [Builder35::Parallel, Builder35::Gray] {
            bits35(
                &y,
                &run_arm35(i, &packed, plan.view(), &x, &[b; 2]),
                "synthetic",
                0,
            );
        }
    }
    crate::team::set(false);
}
