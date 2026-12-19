// First layer in the independent inference adapter.
impl Fused<'_> {
    pub fn output_geometry(&self) -> (Vec<State>, State) {
        let mut rows = vec![[0.; D]; D];
        for (v, r) in rows
            .iter_mut()
            .zip(self.0.layers[0].o.data.chunks_exact(18 * 9))
        {
            expand(r, v);
        }
        (rows, self.0.output)
    }
    pub fn context(
        &self,
        token: usize,
        kv: &mut Cache,
        first: &First,
        tiles: &Stripes,
    ) -> (State, State) {
        let t = kv.pos;
        assert!(t < MAX && token < VOC);
        let (e, qkv) = first
            .rows
            .get(first.map[token])
            .copied()
            .unwrap_or_else(|| {
                let mut e = [0.; D];
                expand(&self.0.embedding[token * 162..][..162], &mut e);
                let l = &self.0.layers[0];
                (e, integer::<3, { 3 * D }>(&l.q, &norm(&e, &l.an)))
            });
        let mut q: State = qkv[..D].try_into().unwrap();
        let mut k: State = qkv[D..2 * D].try_into().unwrap();
        for vec in [&mut q, &mut k] {
            for (j, v) in vec
                .chunks_exact_mut(H)
                .flat_map(|h| h.chunks_exact_mut(2).enumerate())
            {
                let (s, c) = self.0.rot[t][j];
                (v[0], v[1]) = (v[0] * c - v[1] * s, v[0] * s + v[1] * c);
            }
        }
        kv.key[t] = k;
        kv.value[t].copy_from_slice(&qkv[2 * D..]);
        let mut a = [0.; D];
        let mut tmp = [0.; 8 * H];
        crate::split(&mut tmp, |off, part| {
            for (j, dst) in part.chunks_exact_mut(H).enumerate() {
                let h = off / H + j;
                if h < 6 {
                    attend::<false>(&q, kv, 0, t, tiles, h, dst);
                }
            }
        });
        a.copy_from_slice(&tmp[..D]);
        kv.pos += 1;
        (e, a)
    }
}
impl First {
    pub fn embedding(&self, t: usize) -> State {
        self.rows[self.map[t]].0
    }
}
