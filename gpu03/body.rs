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

// Each 32-row tile is stored as [block][packed-word][row].
impl Image {
    pub fn tile03(&self) -> (Vec<u32>, Vec<f32>) {
        let mut codes = vec![0; self.digits.len() / 4];
        let mut scales = vec![0.; self.scales.len()];
        for layer in 0..6 {
            for (start, rows, n) in [
                (0, 864, 9),
                (7776, 288, 9),
                (10368, 768, 9),
                (17280, 768, 9),
                (24192, 288, 24),
            ] {
                let base = layer * 31104 + start;
                for tile in (0..rows).step_by(32) {
                    for j in 0..n {
                        for lane in 0..32 {
                            let from = base + (tile + lane) * n + j;
                            let to = base + tile * n + j * 32 + lane;
                            scales[to] = self.scales[from];
                            for k in 0..4 {
                                let off = from * 16 + k * 4;
                                codes[(to - lane) * 4 + k * 32 + lane] = u32::from_le_bytes(
                                    self.digits[off..off + 4].try_into().unwrap(),
                                );
                            }
                        }
                    }
                }
            }
        }
        (codes, scales)
    }
}
