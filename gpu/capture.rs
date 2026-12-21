pub fn capture(m: &Model, seqs: &[Vec<usize>], path: &str) {
    let mut bytes = Vec::new();
    for name in ["ffn_gate", "ffn_up", "ffn_down"] {
        let a = m.get(&format!("blk.0.{name}.weight")).unwrap();
        assert_eq!(a.kind, 2);
        for b in a.data(m).chunks_exact(18) {
            bytes.extend_from_slice(&b[2..]);
            bytes.extend_from_slice(&scale(b).to_le_bytes());
        }
    }
    assert_eq!(bytes.len(), 20736 * 20);
    let mut net = Fused::new(m);
    net.pack_panels();
    crate::team::set(true);
    let table = First::new(&net, &[]);
    let l = &net.0.layers[0];
    let mut inputs = Vec::new();
    for seq in seqs {
        let mut live = Live::new();
        let mut f = Frame::empty();
        for (t, &id) in seq.iter().enumerate() {
            f.project(&net, &table, id, t, 0, false);
            f.publish(&mut live, &table, id, t, 0, false);
            f.attend(l, &live, &table, 0, t, false);
            live.kv.pos = t + 1;
        }
        let u = norm(&f.x, &l.fnorm);
        let h = paired_gate::<3>(&l.gate, &u);
        let mut y = f.x;
        ff40::<1>(l, &u, &mut y);
        for a in [&u[..], &f.x[..], &h[..], &y[..]] {
            for v in a {
                assert!(v.is_finite());
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        for g in u.chunks_exact(32).chain(h.chunks_exact(32)) {
            let d = quant::<3>(g);
            bytes.extend_from_slice(&d.scale.to_le_bytes());
            for c in [d.high, d.low, d.tail] {
                for v in c.q {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        inputs.push((u, f.x));
    }
    let mut times = vec![vec![]; 16];
    for p in 0..22 {
        for k in 0..16 {
            let i = if p % 2 == 0 { k } else { 15 - k };
            let (u, mut x) = inputs[i];
            let t = std::time::Instant::now();
            ff40::<1>(l, std::hint::black_box(&u), &mut x);
            std::hint::black_box(&x);
            let ns = t.elapsed().as_nanos() as u32;
            if p >= 2 {
                times[i].push(ns);
            }
        }
    }
    crate::team::set(false);
    for a in &mut times {
        a.sort();
        bytes.extend_from_slice(&((a[9] + a[10]) / 2).to_le_bytes());
    }
    let mut out = b"TTG01LE1".to_vec();
    out.extend(bytes);
    let mut med: Vec<_> = times[8..].iter().map(|v| (v[9] + v[10]) / 2).collect();
    med.sort();
    std::fs::write(
        std::path::Path::new(path).with_file_name("cpu.txt"),
        format!(
            "TT40 Relay confirmation median {:.2} us\n",
            (med[3] + med[4]) as f64 / 2000.
        ),
    )
    .unwrap();
    std::fs::write(path, out).unwrap();
}
