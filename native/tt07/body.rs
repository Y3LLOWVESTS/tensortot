// Independent CPU adapter. TT06 remains the reference for three-digit evaluation.
pub struct First {
    map: Vec<usize>,
    rows: Vec<InputRow>,
}
impl First {
    pub fn new(m: &Fused, ids: &[usize]) -> Self {
        let mut map = vec![usize::MAX; VOC];
        let mut rows = vec![];
        for &t in ids {
            map[t] = rows.len();
            let mut x = [0.; D];
            let stride = D / 32 * 18;
            expand(&m.0.embedding[t * stride..][..stride], &mut x);
            let l = &m.0.layers[0];
            rows.push((x, integer::<3, { D * 3 }>(&l.q, &norm(&x, &l.an))));
        }
        Self { map, rows }
    }
}
// Select the last digit per activation block. The four partitions use the same mask.
// High-energy blocks keep more precision. Always protect Q/K/V because K,V persist.
fn selective<const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
    let n = x.len() / 32;
    assert!(
        n <= 24
            && n * 32 == x.len()
            && N % 32 == 0
            && w.data.len() == N * n * 16
            && w.scales.len() == N * n
    );
    let mut digits = [Digits::default(); 24];
    let mut peak = 0f32;
    for (p, g) in digits.iter_mut().zip(x.chunks_exact(32)) {
        *p = quant::<3>(g);
        peak = peak.max(p.scale);
    }
    let cutoff = 0.65 * peak;
    let mut out = [0.; N];
    crate::split(&mut out, |start, ys| unsafe {
        let mask = _mm256_set1_epi8(15);
        for (r, y) in ys.chunks_exact_mut(8).enumerate() {
            let mut sum = _mm256_setzero_ps();
            for (j, p) in digits[..n].iter().enumerate() {
                let idx = ((start / 8 + r) * n + j) * 8;
                let mut c = [_mm256_setzero_si256(); 8];
                for k in 0..4 {
                    let a = _mm256_loadu_si256(w.data.as_ptr().add(idx * 16 + k * 32).cast());
                    c[k] = _mm256_and_si256(a, mask);
                    c[k + 4] = _mm256_and_si256(_mm256_srli_epi16::<4>(a), mask);
                }
                let mut v = _mm256_add_ps(
                    dot_panel(&c, &p.high),
                    _mm256_mul_ps(dot_panel(&c, &p.low), _mm256_set1_ps(1. / 254.)),
                );
                if p.scale >= cutoff {
                    v = _mm256_add_ps(
                        v,
                        _mm256_mul_ps(dot_panel(&c, &p.tail), _mm256_set1_ps(1. / 64516.)),
                    );
                }
                let scale = _mm256_mul_ps(
                    _mm256_loadu_ps(w.scales.as_ptr().add(idx)),
                    _mm256_set1_ps(p.scale),
                );
                sum = _mm256_add_ps(sum, _mm256_mul_ps(v, scale));
            }
            _mm256_storeu_ps(y.as_mut_ptr(), sum);
        }
    });
    out
}
fn layer_project<const MODE: usize, const N: usize>(m: &Matrix, x: &[f32]) -> [f32; N] {
    match MODE {
        1 => integer::<2, N>(m, x),
        2 => selective(m, x),
        _ => integer::<3, N>(m, x),
    }
}
impl Fused<'_> {
    pub fn run<const MODE: usize>(
        &self,
        token: usize,
        kv: &mut Cache,
        table: &First,
        layers: usize,
    ) -> State {
        let t = kv.pos;
        assert!(t < MAX && token < VOC && (1..=6).contains(&layers));
        let entry = table.rows.get(table.map[token]);
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e;
        } else {
            let stride = D / 32 * 18;
            expand(&self.0.embedding[token * stride..][..stride], &mut x);
        }
        for (l, layer) in self.0.layers.iter().take(layers).enumerate() {
            let base = l * MAX;
            let qkv = if let (0, Some((_, q))) = (l, entry) {
                *q
            } else {
                integer::<3, { 3 * D }>(&layer.q, &norm(&x, &layer.an))
            };
            let mut q: State = qkv[..D].try_into().unwrap();
            let mut k: State = qkv[D..D * 2].try_into().unwrap();
            for z in [&mut q, &mut k] {
                for pair in z
                    .chunks_exact_mut(H)
                    .flat_map(|v| v.chunks_exact_mut(2).enumerate())
                {
                    let (i, p) = pair;
                    let (s, c) = self.0.rot[t][i];
                    (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
                }
            }
            kv.key[base + t] = k;
            kv.value[base + t] = qkv[D * 2..].try_into().unwrap();
            let mut a = [0.; D];
            for h in (0..D).step_by(H) {
                let mut scores = [0.; MAX];
                let mut peak = f32::NEG_INFINITY;
                for (p, v) in scores[..=t].iter_mut().enumerate() {
                    *v = dot(&q[h..h + H], &kv.key[base + p][h..h + H]) / (H as f32).sqrt();
                    peak = peak.max(*v);
                }
                let mut sum = 0.;
                for v in &mut scores[..=t] {
                    *v = (*v - peak).exp();
                    sum += *v;
                }
                for (p, v) in scores[..=t].iter().enumerate() {
                    let weight = v / sum;
                    for i in h..h + H {
                        a[i] += weight * kv.value[base + p][i];
                    }
                }
            }
            let att: State = layer_project::<MODE, _>(&layer.o, &a);
            for i in 0..D {
                x[i] += att[i];
            }
            let n = norm(&x, &layer.fnorm);
            let p: [f32; 2 * F] = layer_project::<MODE, _>(&layer.gate, &n);
            let g: [f32; F] = std::array::from_fn(|i| p[i] / (1. + (-p[i]).exp()) * p[i + F]);
            let y: State = layer_project::<MODE, _>(&layer.down, &g);
            for i in 0..D {
                x[i] += y[i];
            }
        }
        kv.pos += 1;
        norm(&x, &self.0.output)
    }
}

pub fn smol_digits<const P: usize>(x: &[f32]) -> ([[i32; 8]; 3], f32) {
    let d = quant::<P>(x);
    ([d.high.q, d.low.q, d.tail.q], d.scale)
}
