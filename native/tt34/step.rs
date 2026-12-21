include!("motion.rs");
impl Program34 {
    pub fn step<const M: usize, const AUDIT: bool>(
        &self,
        net: &Fused,
        tok: usize,
        kv: &mut Cache,
        first: &First,
        history: Option<&mut History34>,
    ) -> State {
        assert!(M == self.mode && AUDIT == history.is_some());
        let mut tracker = history;
        let t = kv.pos;
        assert!(t < MAX && tok < VOC);
        let first_row = first.rows.get(first.map[tok]);
        let mut x = [0.; D];
        if let Some((e, _)) = first_row {
            if AUDIT {
                tracker.as_mut().unwrap().table_hits += 1;
            }
            x = *e;
        } else {
            expand(&net.0.embedding[tok * 162..][..162], &mut x);
        }
        for (l, layer) in net.0.layers.iter().enumerate() {
            let b = l * MAX;
            let [mq, mo, mg, md] = &self.maps[l];
            let mut tap = |m, values: &[f32]| {
                if AUDIT {
                    tracker.as_mut().unwrap().visit(
                        t,
                        l,
                        m,
                        values,
                        &self.maps[l][m],
                        [&layer.q, &layer.o, &layer.gate, &layer.down][m],
                    );
                }
            };
            let a = if let (0, Some((_, cached))) = (l, first_row) {
                *cached
            } else {
                let u = norm(&x, &layer.an);
                tap(0, &u);
                mq.project::<M, 9, { 3 * D }, false>(&layer.q.scales, &u)
            };
            let mut q: State = a[..D].try_into().unwrap();
            let mut key: State = a[D..2 * D].try_into().unwrap();
            rotary(&mut q, &mut key, &net.0.rot[t]);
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
            tap(1, &tmp[..D]);
            let att = mo.project::<M, 9, D, false>(&layer.o.scales, &tmp[..D]);
            for i in 0..D {
                x[i] += att[i];
            }
            let u = norm(&x, &layer.fnorm);
            tap(2, &u);
            let hidden = mg.project::<M, 9, F, true>(&layer.gate.scales, &u);
            tap(3, &hidden);
            let down = md.project::<M, 24, D, false>(&layer.down.scales, &hidden);
            for i in 0..D {
                x[i] += down[i];
            }
        }
        kv.pos += 1;
        norm(&x, &net.0.output)
    }
}
