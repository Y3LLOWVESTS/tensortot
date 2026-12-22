// Export only the original (non-panelled) Fused matrices.
pub struct Image {
    pub embeds: Vec<f32>,
    pub norms: Vec<f32>,
    pub rot: Vec<f32>,
    pub expanded: Vec<f32>,
    pub digits: Vec<u8>,
    pub scales: Vec<f32>,
}
impl Fused<'_> {
    pub fn image02(&self) -> Image {
        let mut embeds = vec![0.; VOC * D];
        expand(self.0.embedding, &mut embeds);
        let mut norms = vec![];
        let mut rot = vec![];
        let mut expanded = vec![];
        let mut digits = vec![];
        let mut scales = vec![];
        for l in &self.0.layers {
            norms.extend_from_slice(&l.an);
            norms.extend_from_slice(&l.fnorm);
            for (mat, len) in [
                (&l.q, 3 * D * D),
                (&l.o, D * D),
                (&l.gate, 2 * F * D),
                (&l.down, D * F),
            ] {
                assert_eq!(mat.data.len(), len / 32 * 18);
                let off = expanded.len();
                expanded.resize(off + len, 0.);
                expand(&mat.data, &mut expanded[off..]);
                for b in mat.data.chunks_exact(18) {
                    digits.extend_from_slice(&b[2..]);
                    scales.push(scale(b));
                }
            }
        }
        norms.extend_from_slice(&self.0.output);
        for p in &self.0.rot {
            for &(s, c) in p {
                rot.extend_from_slice(&[s, c]);
            }
        }
        assert_eq!(
            (rot.len(), norms.len(), expanded.len()),
            (128 * 48, 13 * 288, 5971968)
        );
        Image {
            embeds,
            norms,
            rot,
            expanded,
            digits,
            scales,
        }
    }
}
impl Cache {
    pub fn drift02(&self, kv: &[f32], pos: usize) -> [f32; 6] {
        assert_eq!(kv.len(), 2 * MAX * L * D);
        assert!(pos <= self.pos);
        let mut delta = [0f32; 6];
        for (bank, data) in [&self.key, &self.value].into_iter().enumerate() {
            for layer in 0..L {
                for t in 0..pos {
                    let start = ((bank * L + layer) * MAX + t) * D;
                    for (i, &x) in data[layer * MAX + t].iter().enumerate() {
                        let y = kv[start + i];
                        assert!(
                            x.is_finite() && y.is_finite(),
                            "Nonfinite or missing KV at {layer}/{t}/{i}"
                        );
                        delta[layer] = delta[layer].max((x - y).abs());
                    }
                }
            }
        }
        delta
    }
}

impl Fused<'_> {
    // Stateless layer-zero QKV only. No context, rotary position, or answer history.
    pub fn hot05(&self, first: &First) -> (Vec<u32>, Vec<f32>) {
        let mut map = vec![u32::MAX; VOC];
        let mut data = Vec::new();
        for (id, &index) in first.map.iter().enumerate() {
            if index == usize::MAX {
                continue;
            }
            let mut x = [0.; D];
            let stride = D / 32 * 18;
            expand(&self.0.embedding[id * stride..(id + 1) * stride], &mut x);
            let q: [f32; 3 * D] = mul(&self.0.layers[0].q, &norm(&x, &self.0.layers[0].an));
            map[id] = (data.len() / (3 * D)) as u32;
            data.extend_from_slice(&q);
        }
        assert!(!data.is_empty() && data.iter().all(|x| x.is_finite()));
        (map, data)
    }
}

// Host replica of the new relay's arithmetic and reduction geometry.
// This checks the design on one actual layer-zero FFN; Metal is separately
// validated by the live decoder's reply and aligned-cache checks.
impl Fused<'_> {
    pub fn relay_check05(&self) {
        fn prepare(x: &[f32]) -> (Vec<i32>, Vec<f32>) {
            let mut q = Vec::with_capacity(x.len());
            let mut scales = Vec::new();
            for part in x.chunks_exact(32) {
                let peak = part.iter().fold(0f32, |m, &v| m.max(v.abs()));
                scales.push((peak / 127.) * (1. / 64516.));
                for &v in part {
                    let z = if peak == 0. { 0. } else { v * (127. / peak) };
                    let h = z.round_ties_even();
                    let k = (z - h) * 254.;
                    let l = k.round_ties_even();
                    let t = ((k - l) * 254.).round_ties_even();
                    q.push((h as i32 * 64516 + l as i32 * 254 + t as i32).clamp(-8193532, 8193532));
                }
            }
            (q, scales)
        }
        fn project<const R: usize>(w: &Matrix, q: &[i32], s: &[f32], lanes: usize) -> [f32; R] {
            let n = s.len();
            assert_eq!(w.data.len(), R * n * 18);
            std::array::from_fn(|row| {
                let mut partial = [0f32; 16];
                for lane in 0..lanes {
                    for j in 0..n {
                        let b = row * n + j;
                        let mut acc = 0i32;
                        for k in (lane..16).step_by(lanes) {
                            let c = w.data[b * 18 + 2 + k];
                            acc += (i32::from(c & 15) - 8) * q[j * 32 + k]
                                + (i32::from(c >> 4) - 8) * q[j * 32 + 16 + k];
                        }
                        partial[lane] += acc as f32 * (w.scales[b] * s[j]);
                    }
                }
                partial[..lanes].iter().sum()
            })
        }
        let l = &self.0.layers[0];
        let mut x = [0.; D];
        let stride = D / 32 * 18;
        expand(&self.0.embedding[stride..stride * 2], &mut x);
        let qkv: [f32; 3 * D] = mul(&l.q, &norm(&x, &l.an));
        let att: [f32; D] = mul(&l.o, &qkv[2 * D..]);
        for (a, b) in x.iter_mut().zip(att) {
            *a += b;
        }
        let u = norm(&x, &l.fnorm);
        let g: [f32; 2 * F] = mul(&l.gate, &u);
        let (q, s) = prepare(&u);
        let h: [f32; 2 * F] = project(&l.gate, &q, &s, 8);
        let hidden = |v: &[f32; 2 * F]| -> [f32; F] {
            std::array::from_fn(|i| v[i] / (1. + (-v[i]).exp()) * v[i + F])
        };
        let gold = hidden(&g);
        let (q, s) = prepare(&hidden(&h));
        let down: [f32; D] = project(&l.down, &q, &s, 16);
        let ref_down: [f32; D] = mul(&l.down, &gold);
        let compare = |a: &[f32], b: &[f32]| {
            let mut peak = 0f32;
            for (&x, &y) in a.iter().zip(b) {
                let err = (x - y).abs();
                assert!(
                    x.is_finite() && y.is_finite() && err <= 1e-4 + 2e-5 * y.abs(),
                    "relay host error {x} {y}"
                );
                peak = peak.max(err);
            }
            peak
        };
        println!("GPU05 host relay | gate/up max {:.3e} | down max {:.3e} | PASS (one real FFN, not Metal)",compare(&h,&g),compare(&down,&ref_down));
    }
}
