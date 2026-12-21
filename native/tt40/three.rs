// The normal and reduced paths share the same position, rotary and attention
// operations. Only the number of signed base-254 activation digits changes.
// The original three-digit first-layer table stays valid for either mode.
impl Fused<'_> {
    pub fn digits33<const N: usize>(&self, tok: usize, kv: &mut Cache, first: &First) -> State {
        let t = kv.pos;
        assert!(t < MAX && tok < VOC && (N == 2 || N == 3));
        let first_row = first.rows.get(first.map[tok]);
        let mut x = [0.; D];
        if let Some((e, _)) = first_row {
            x = *e;
        } else {
            expand(&self.0.embedding[tok * 162..][..162], &mut x);
        }
        for (layer_id, layer) in self.0.layers.iter().enumerate() {
            let b = layer_id * MAX;
            let a = if let (0, Some((_, cached))) = (layer_id, first_row) {
                *cached
            } else {
                tandem::<N, { 3 * D }>(&layer.q, &norm(&x, &layer.an))
            };
            let mut q: State = a[..D].try_into().unwrap();
            let mut key: State = a[D..2 * D].try_into().unwrap();
            rotary(&mut q, &mut key, &self.0.rot[t]);
            kv.key[b + t] = key;
            kv.value[b + t].copy_from_slice(&a[2 * D..]);
            let mut tmp = [0.; 8 * H];
            if t < 15 {
                for (i, dst) in tmp[..D].chunks_exact_mut(H).enumerate() {
                    lanes::<0>(&q, kv, b, t, i, dst);
                }
            } else {
                crate::split(&mut tmp, |start, part| {
                    for (j, dst) in part.chunks_exact_mut(H).enumerate() {
                        let i = start / H + j;
                        if i < 6 {
                            lanes::<0>(&q, kv, b, t, i, dst);
                        }
                    }
                });
            }
            let att = tandem::<N, D>(&layer.o, &tmp[..D]);
            for i in 0..D {
                x[i] += att[i];
            }
            let hidden = paired_gate::<N>(&layer.gate, &norm(&x, &layer.fnorm));
            let down = tandem::<N, D>(&layer.down, &hidden);
            for i in 0..D {
                x[i] += down[i];
            }
        }
        kv.pos += 1;
        norm(&x, &self.0.output)
    }
}
