// TT07 kept two gains and an offset per block even on symmetric tensors.
// Keep the calibrated operator untouched for affine and split-gain blocks.
#[repr(C)]
struct Sym<const B: usize> {
    s: f32,
    raw: [u8; B],
}
struct Plan {
    byte: Vec<Sym<32>>,
    five: Vec<Sym<20>>,
}
#[inline(always)]
unsafe fn expand32<const B: usize>(b: &Sym<B>) -> __m256i {
    if B == 32 {
        return _mm256_loadu_si256(b.raw.as_ptr().cast());
    }
    assert_eq!(B, 20);
    let x = _mm_loadu_si128(b.raw.as_ptr().cast());
    let lo = _mm256_and_si256(
        _mm256_set_m128i(_mm_srli_epi16::<4>(x), x),
        _mm256_set1_epi8(15),
    );
    let upper = _mm256_set1_epi32(i32::from_le_bytes(b.raw[16..20].try_into().unwrap()));
    let lane = _mm256_setr_epi32(
        0, 0, 0x01010101, 0x01010101, 0x02020202, 0x02020202, 0x03030303, 0x03030303,
    );
    let bits = _mm256_shuffle_epi8(upper, lane);
    let mask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let neg = _mm256_cmpeq_epi8(_mm256_and_si256(bits, mask), _mm256_setzero_si256());
    _mm256_or_si256(lo, _mm256_and_si256(neg, _mm256_set1_epi8(-16)))
}
fn project<const B: usize>(weights: &[Sym<B>], x: &[f32]) -> Vec<f32> {
    let n = x.len() / 32;
    assert!((B == 32 || B == 20) && n > 0 && x.len() == 32 * n && weights.len() % (4 * n) == 0);
    let mut out = vec![0.; weights.len() / n];
    split(&mut out, |start, ys| unsafe {
        for (row, y) in weights[start * n..].chunks_exact(n).zip(ys) {
            let mut a = _mm256_setzero_ps();
            for (j, b) in row.iter().enumerate() {
                let s = _mm256_set1_ps(b.s);
                let v = expand32(b);
                let l = _mm256_castsi256_si128(v);
                let h = _mm256_extracti128_si256::<1>(v);
                for (k, t) in [l, _mm_srli_si128::<8>(l), h, _mm_srli_si128::<8>(h)]
                    .into_iter()
                    .enumerate()
                {
                    let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(t));
                    let w = _mm256_add_ps(_mm256_mul_ps(q, s), _mm256_setzero_ps());
                    let z = _mm256_loadu_ps(x.as_ptr().add(32 * j + 8 * k));
                    a = _mm256_add_ps(a, _mm256_mul_ps(w, z));
                }
            }
            let z: [f32; 8] = std::mem::transmute(a);
            *y = z.iter().sum();
        }
    });
    out
}
impl Plan {
    fn new(w: &Matrix, kind: u32, stats: &mut [usize; 4]) -> Self {
        let mut byte = Vec::new();
        let mut five = Vec::new();
        let old = w.blocks.len() * std::mem::size_of::<Block>();
        stats[0] += old;
        if !matches!(kind, 6 | 8) {
            assert!(matches!(kind, 12 | 14));
            stats[1] += old;
            stats[2] += old;
            return Self { byte, five };
        }
        byte.reserve_exact(w.blocks.len());
        if kind == 6 {
            five.reserve_exact(w.blocks.len());
        }
        for b in &w.blocks {
            assert!(b.gain[0].is_finite() && b.gain[0] == b.gain[1] && b.add == 0.);
            let raw = b.code.map(|x| x as u8);
            byte.push(Sym { s: b.gain[0], raw });
            if kind == 6 {
                let mut raw = [0u8; 20];
                for (i, &x) in b.code.iter().enumerate() {
                    assert!((-16..16).contains(&x));
                    let v = (x + 16) as u8;
                    raw[i % 16] |= (v & 15) << (4 * (i / 16));
                    raw[16 + i / 8] |= (v >> 4) << (i % 8);
                }
                let z = Sym { s: b.gain[0], raw };
                let back: [i8; 32] = unsafe { std::mem::transmute(expand32(&z)) };
                assert_eq!(back, b.code);
                five.push(z);
            }
            stats[3] += 32;
        }
        let bs = std::mem::size_of_val(&byte[..]);
        stats[1] += bs;
        stats[2] += if five.is_empty() {
            bs
        } else {
            std::mem::size_of_val(&five[..])
        };
        Self { byte, five }
    }
    fn apply<const A: usize>(&self, m: &Matrix, x: &[f32]) -> Vec<f32> {
        if A == 0 || self.byte.is_empty() {
            m.mul::<0>(x)
        } else if A == 2 && !self.five.is_empty() {
            project(&self.five, x)
        } else {
            project(&self.byte, x)
        }
    }
}
struct Layout {
    layers: Vec<[Plan; 7]>,
    head: Plan,
}
impl Layout {
    fn new(n: &Net, m: &Model) -> (Self, [usize; 4]) {
        let mut sizes = [0; 4];
        let layers =
            n.ls.iter()
                .enumerate()
                .map(|(i, l)| {
                    [
                        ("attn_q", &l.q),
                        ("attn_k", &l.k),
                        ("attn_v", &l.v),
                        ("attn_output", &l.o),
                        ("ffn_gate", &l.gate),
                        ("ffn_up", &l.up),
                        ("ffn_down", &l.down),
                    ]
                    .map(|(s, w)| {
                        Plan::new(
                            w,
                            m.get(&format!("blk.{i}.{s}.weight")).unwrap().kind,
                            &mut sizes,
                        )
                    })
                })
                .collect();
        let head = Plan::new(&n.emb, m.get("token_embd.weight").unwrap().kind, &mut sizes);
        (Self { layers, head }, sizes)
    }
}
impl Net {
    fn hidden<const A: usize>(&self, id: usize, kv: &mut [Kv], layout: &Layout) -> Vec<f32> {
        let n = D / 32;
        let mut x: Vec<_> = (0..D)
            .map(|i| self.emb.blocks[id * n + i / 32].at(i % 32))
            .collect();
        for ((l, c), plan) in self.ls.iter().zip(kv).zip(&layout.layers) {
            let u = norm(&x, &l.an);
            let t = c.ks.len();
            let mut q = plan[0].apply::<A>(&l.q, &u);
            let mut k = plan[1].apply::<A>(&l.k, &u);
            rotate(&mut q, t);
            rotate(&mut k, t);
            c.ks.push(k);
            c.vs.push(plan[2].apply::<A>(&l.v, &u));
            let mut a = [0.; D];
            for h in 0..9 {
                let r = h * 64;
                let b = h / 3 * 64;
                let mut scores = [0.; CAP + 4];
                let p = &mut scores[..=t];
                for (s, key) in p.iter_mut().zip(&c.ks) {
                    *s = (0..64).map(|i| q[r + i] * key[b + i]).sum::<f32>() / 8.;
                }
                let peak = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in p.iter_mut() {
                    *s = (*s - peak).exp();
                }
                let z = p.iter().sum::<f32>();
                for (&s, v) in p.iter().zip(&c.vs) {
                    let w = s / z;
                    for i in 0..64 {
                        a[r + i] += w * v[b + i];
                    }
                }
            }
            for (dst, z) in x.iter_mut().zip(plan[3].apply::<A>(&l.o, &a)) {
                *dst += z;
            }
            let u = norm(&x, &l.fnorm);
            let mut g = plan[4].apply::<A>(&l.gate, &u);
            for (v, y) in g.iter_mut().zip(plan[5].apply::<A>(&l.up, &u)) {
                *v = *v / (1. + (-*v).exp()) * y;
            }
            for (dst, z) in x.iter_mut().zip(plan[6].apply::<A>(&l.down, &g)) {
                *dst += z;
            }
        }
        norm(&x, &self.out)
    }
    fn fast<const A: usize>(&self, id: usize, kv: &mut [Kv], plan: &Layout) -> usize {
        let v = self.hidden::<A>(id, kv, plan);
        let scores = plan.head.apply::<A>(&self.emb, &v);
        assert!(scores.iter().all(|v| v.is_finite()));
        best(&scores)
    }
}
const STARTS: [[usize; 4]; 12] = [
    [6403, 1980, 253, 655],
    [504, 1838, 8180, 436],
    [49, 2066, 2382, 1076],
    [2705, 1194, 260, 2644],
    [504, 3575, 282, 4649],
    [49, 2583, 416, 1658],
    [2427, 3908, 34294, 357],
    [2068, 1440, 260, 2301],
    [4590, 314, 634, 2909],
    [504, 7011, 282, 4011],
    [49, 5575, 418, 3426],
    [2068, 919, 253, 7118],
];
const TRAIN: [[usize; 4]; 8] = [
    [504, 6376, 314, 4461],
    [12615, 314, 1135, 282],
    [788, 260, 713, 282],
    [1882, 737, 288, 1042],
    [504, 2380, 282, 260],
    [1937, 260, 2388, 314],
    [504, 4626, 436, 1035],
    [504, 6644, 436, 1440],
];
fn pre(n: &Net, p: &[usize]) -> Vec<Kv> {
    let mut kv = vec![Kv::default(); N];
    for &id in &p[..3] {
        n.step::<0>(id, &mut kv, false);
    }
    kv
}
pub fn test(path: &Path, out: &Path, probe: bool, book: &mut crate::Ledger) {
    let start = Instant::now();
    let m = Model::open(path).unwrap();
    let n = Net::new(&m);
    let pack = Instant::now();
    let (plan, sizes) = Layout::new(&n, &m);
    let packms = pack.elapsed().as_secs_f64() * 1000.;
    drop(m);
    println!("Smol | {:.2}s setup ({packms:.0} ms layouts) | matrix bytes {} / {} / {} | {} symmetric weights",start.elapsed().as_secs_f64(),sizes[0],sizes[1],sizes[2],sizes[3]);
    let mut trial = crate::Trial::new("smol", &["TeamBase", "SymByte", "SplitFive"], &[0, 0, 0]);
    crate::team::set(true);
    let mut scores = 0;
    let mut hist = pre(&n, &TRAIN[0]);
    let mut t = TRAIN[0][3];
    for _ in 0..4 {
        let mut copy = hist.clone();
        let mut alt = hist.clone();
        let mut ctrl = hist.clone();
        let x = n.hidden::<0>(t, &mut hist, &plan);
        let y = n.hidden::<1>(t, &mut copy, &plan);
        let z = n.hidden::<2>(t, &mut alt, &plan);
        let gold = n.emb.mul::<0>(&x);
        let a = plan.head.apply::<1>(&n.emb, &y);
        let b = plan.head.apply::<2>(&n.emb, &z);
        for (u, v, w) in [(&x, &y, &z), (&gold, &a, &b)] {
            for i in 0..u.len() {
                assert_eq!(u[i].to_bits(), v[i].to_bits());
                assert_eq!(u[i].to_bits(), w[i].to_bits());
            }
        }
        for j in 0..N {
            for (u, v, w) in [
                (&hist[j].ks, &copy[j].ks, &alt[j].ks),
                (&hist[j].vs, &copy[j].vs, &alt[j].vs),
            ] {
                let k = u.len() - 1;
                for i in 0..K {
                    assert_eq!(u[k][i].to_bits(), v[k][i].to_bits());
                    assert_eq!(u[k][i].to_bits(), w[k][i].to_bits());
                }
            }
        }
        scores += gold.len();
        assert_eq!(best(&gold), n.step::<0>(t, &mut ctrl, true));
        t = best(&gold);
    }
    crate::team::set(false);
    for (i, p) in STARTS.iter().enumerate() {
        let c = crate::Case {
            label: format!("smol{i}"),
            p: p.to_vec(),
            limit: CAP,
            set: if i < 4 { "legacy" } else { "hold" },
        };
        let base = pre(&n, p);
        trial.play(&c, i, book, |a| {
            let mut k = base.clone();
            let mut t = p[3];
            crate::trial::measure(CAP, || {
                t = match a {
                    0 => n.step::<0>(t, &mut k, true),
                    1 => n.fast::<1>(t, &mut k, &plan),
                    2 => n.fast::<2>(t, &mut k, &plan),
                    _ => unreachable!(),
                };
                t
            })
        });
    }
    trial.show();
    println!("Smol | {scores} score positions checked bitwise per candidate + KV + hidden");
    if probe {
        let query = |p: &[usize; 4]| {
            let mut k = pre(&n, p);
            n.hidden::<0>(p[3], &mut k, &plan)
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>()
        };
        crate::team::set(true);
        let train = TRAIN.iter().map(query).collect();
        let test = STARTS[4..].iter().map(query).collect();
        crate::team::set(false);
        let rows = n
            .emb
            .blocks
            .chunks_exact(D / 32)
            .map(|row| (0..D).map(|j| row[j / 32].at(j % 32) as f64).collect())
            .collect();
        drop(plan);
        drop(n);
        crate::field::screen("smol", out, rows, train, test);
    }
}
