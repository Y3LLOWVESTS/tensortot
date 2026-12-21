pub struct Head41 {
    tiles: Vec<crate::model::Tile41>,
    scales: Vec<[f32; 16]>,
}
impl Head41 {
    pub fn new(e: &Envelope) -> Self {
        let q = |r: usize, j: usize, c: usize| {
            (e.codes[(r / 8 * 9 + j) * 8 + c / 4][r % 8 * 4 + c % 4] ^ 128) >> 4
        };
        let mut tiles = Vec::with_capacity(U / 16 * 9);
        let mut scales = Vec::with_capacity(U / 16 * 9);
        for r in (0..U).step_by(16) {
            for j in 0..9 {
                let tile = crate::model::Tile41(std::array::from_fn(|g| {
                    std::array::from_fn(|k| {
                        q(r + k / 2, j, 2 * g + k % 2) | (q(r + k / 2, j, 16 + 2 * g + k % 2) << 4)
                    })
                }));
                for k in 0..16 {
                    for c in 0..32 {
                        assert_eq!(
                            (tile.0[(c % 16) / 2][2 * k + c % 2] >> (4 * (c / 16))) & 15,
                            q(r + k, j, c)
                        )
                    }
                }
                scales.push(std::array::from_fn(|k| {
                    e.factors[(r + k) / 8 * 9 + j][(r + k) % 8]
                }));
                tiles.push(tile);
            }
        }
        Self { tiles, scales }
    }
    pub fn bytes(&self) -> usize {
        self.tiles.len() * 256 + self.scales.len() * 64
    }
}
impl Head41 {
    pub fn pick(&self, bands: &Bands, e: &mut Envelope, original: &Head, x: &State) -> usize {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        e.score(&q, 0, FIRST);
        let mut win = f32::NEG_INFINITY;
        let mut token = usize::MAX;
        for i in 0..FIRST {
            if e.scores[i] > win || (e.scores[i] == win && e.ids[i] < token) {
                win = e.scores[i];
                token = e.ids[i];
            }
        }
        let (mut z, mut sq) = (0f64, 0f64);
        let mut biases = [0i32; 9];
        for (j, u) in q.iter().enumerate() {
            let mut dot = 0f64;
            let mut ss = 0i32;
            for (k, &v) in u.q.iter().enumerate() {
                dot += e.anchor[j * 32 + k] * v as f64;
                ss += v as i32 * v as i32;
                biases[j] += v as i32;
            }
            z += dot * u.d as f64;
            sq += ss as f64 * (u.d as f64 * u.d as f64);
        }
        let norm = sq.sqrt();
        assert!(norm.is_finite() && norm <= 1e7 && win.is_finite());
        let slack = 1e-5 * (1. + norm);
        let cut = e.bands.partition_point(|b| {
            (if z >= 0. { b.hi } else { b.lo }) * z + b.radius * norm + slack < win as f64
        });
        let end = U - GROUP * cut;

        if end == FIRST {
            return token;
        }
        let slack = (4e-5 * (1. + norm)) as f32;
        let radius = &bands.rad4;
        let tiles = (end - FIRST) / 16;
        assert!(end <= U && (end - FIRST) % 16 == 0);
        let pairs: [[i16; 16]; 9] = q.each_ref().map(|v| {
            std::array::from_fn(|k| i16::from_le_bytes([v.q[2 * k] as u8, v.q[2 * k + 1] as u8]))
        });
        let mut local = [Choice {
            score: win,
            id: token,
        }; 4];
        crate::team::typed(&mut local, |worker, out| unsafe {
            let mut top = Choice {
                score: win,
                id: token,
            };
            for t in worker * tiles / 4..(worker + 1) * tiles / 4 {
                let row = FIRST + 16 * t;
                let mut y = [_mm256_setzero_ps(); 2];
                for j in 0..9 {
                    let k = row / 16 * 9 + j;
                    let raw = crate::model::head_dot41(&self.tiles[k], &pairs[j], 8 * biases[j]);
                    // 32 * sum(q*x) - 241 * sum(x)
                    // = 32 * sum((q-8)*x) + 15 * sum(x).
                    for h in 0..2 {
                        let v = _mm256_add_epi32(
                            _mm256_slli_epi32::<5>(raw[h]),
                            _mm256_set1_epi32(15 * biases[j]),
                        );
                        let scale = _mm256_mul_ps(
                            _mm256_set1_ps(0.5 * q[j].d),
                            _mm256_loadu_ps(self.scales[k].as_ptr().add(8 * h)),
                        );
                        y[h] = _mm256_add_ps(y[h], _mm256_mul_ps(scale, _mm256_cvtepi32_ps(v)));
                    }
                }
                for (h, v) in y.into_iter().enumerate() {
                    let row = row + 8 * h;
                    let pad = _mm256_mul_ps(
                        _mm256_loadu_ps(radius[row..].as_ptr()),
                        _mm256_set1_ps(norm as f32),
                    );
                    let y = v;
                    let upper = _mm256_add_ps(y, _mm256_add_ps(pad, _mm256_set1_ps(slack)));
                    let mut keep = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(
                        upper,
                        _mm256_set1_ps(top.score),
                    )) as u32;
                    while keep != 0 {
                        let idx = row + keep.trailing_zeros() as usize;
                        keep &= keep - 1;
                        let r = e.order[idx];
                        let mut exact = [0.0];
                        fast_project(
                            &original.packed[r * 306..][..306],
                            &original.unique_scales[r * 9..][..9],
                            &q,
                            &mut exact,
                        );
                        top.consider(exact[0], e.ids[idx]);
                    }
                }
            }
            out[0] = top;
        });
        let mut ans = local[0];
        for c in &local[1..] {
            ans.consider(c.score, c.id)
        }
        ans.id
    }
}

#[cfg(test)]
pub fn test_ring_head41() {
    // Artificial rows, two tied maxima in different workers. Reverse the last
    // two contenders' ID order, so a stable merge must handle both tie directions.
    let mut raw = vec![0u8; U * 306];
    raw[301 * 306 + 2] = 127;
    raw[(U - 2) * 306 + 2] = 127;
    raw[400 * 306 + 2] = 128;
    let h = Head {
        packed: raw,
        unique_scales: vec![1. / 4096.; U * 9],
        map: (0..U).map(|i| i as u16).collect(),
        buf: vec![],
    };
    let mut pack = Packed::from_head(&h);
    let mut env = Envelope {
        anchor: [0.; D],
        bands: vec![],
        order: (0..U).collect(),
        codes: pack.codes.clone(),
        factors: pack.factors.clone(),
        scores: vec![0.; U],
        ids: pack.first.clone(),
        scanned: 0,
        upper: 0.,
    };
    // Both rows have the same bits, so only the mapping changes.
    env.order.swap(301, U - 2);
    env.ids.swap(301, U - 2);
    let mut bands = Bands::new(&env);
    let ring = Head41::new(&env);
    for (x, id) in [(1., 301), (-1., 400), (0., 0)] {
        let mut input = [0.; D];
        input[0] = x;
        assert_eq!(pack.pick(&input), id);
        assert_eq!(bands.pick::<true, true>(&mut env, &h, &pack, &input), id);
        assert_eq!(bands.workers40(&mut env, &h, &input), id);
        assert_eq!(ring.pick(&bands, &mut env, &h, &input), id);
    }
}
