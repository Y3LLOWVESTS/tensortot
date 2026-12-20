impl Fused<'_> {
    // The input to layer zero is a function of the token alone. Keys
    // receive the same position rotation as context(), even on a skip.
    pub fn remember17(&self, id: usize, kv: &mut Cache, first: &First) {
        let t = kv.pos;
        assert!(t < MAX && id < VOC);
        let tmp;
        let z = if let Some((_, p)) = first.rows.get(first.map[id]) {
            p
        } else {
            let mut e = [0.; D];
            expand(&self.0.embedding[id * 162..][..162], &mut e);
            let layer = &self.0.layers[0];
            tmp = integer::<3, { 3 * D }>(&layer.q, &norm(&e, &layer.an));
            &tmp
        };
        let key = &mut kv.key[t];
        key.copy_from_slice(&z[D..D * 2]);
        for (j, a) in key
            .chunks_exact_mut(H)
            .flat_map(|h| h.chunks_exact_mut(2).enumerate())
        {
            let (s, c) = self.0.rot[t][j];
            (a[0], a[1]) = (a[0] * c - a[1] * s, a[0] * s + a[1] * c);
        }
        kv.value[t].copy_from_slice(&z[D * 2..]);
        kv.pos += 1;
    }
}
impl Cache {
    pub fn check17(&self, other: &Cache) {
        assert_eq!(self.pos, other.pos);
        let j = self.pos - 1;
        assert_eq!(
            self.key[j].map(f32::to_bits),
            other.key[j].map(f32::to_bits)
        );
        assert_eq!(
            self.value[j].map(f32::to_bits),
            other.value[j].map(f32::to_bits)
        );
    }
}
