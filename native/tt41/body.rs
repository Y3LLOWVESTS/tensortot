struct Layer41 {
    q: Mat41,
    o: Mat41,
    g: Mat41,
    d: Mat41,
}
pub struct Bank41 {
    layers: Vec<Layer41>,
}
impl Bank41 {
    pub fn new(net: &Fused) -> Self {
        Self {
            layers: net
                .0
                .layers
                .iter()
                .map(|l| Layer41 {
                    q: Mat41::from_packed(&l.q, D),
                    o: Mat41::from_packed(&l.o, D),
                    g: Mat41::from_packed(&l.gate, D),
                    d: Mat41::from_packed(&l.down, F),
                })
                .collect(),
        }
    }
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.q.bytes() + l.o.bytes() + l.g.bytes() + l.d.bytes())
            .sum()
    }
}
// A schedule is frozen on independent development inputs. 0 keeps Flow,
// 1 uses the exact ring, 2 uses the mathematically combined three digits,
// 3 uses a single direct signed-16-bit input (tested separately).
#[derive(Clone, Copy, Debug)]
pub struct Route41 {
    pub q: [u8; L],
    pub o: [u8; L],
    pub ff: [u8; L],
    pub head: bool,
}
impl Route41 {
    pub fn flow() -> Self {
        Self {
            q: [0; L],
            o: [0; L],
            ff: [0; L],
            head: false,
        }
    }
    pub fn ring() -> Self {
        Self {
            q: [1; L],
            o: [1; L],
            ff: [1; L],
            head: true,
        }
    }
}
#[inline]
fn proj_route<const N: usize>(kind: u8, w: &Matrix, ring: &Mat41, u: &[f32]) -> [f32; N] {
    match kind {
        0 => tandem::<3, N>(w, u),
        1 => projection41::<0, N>(ring, u),
        2 => projection41::<1, N>(ring, u),
        3 => projection41::<2, N>(ring, u),
        _ => unreachable!(),
    }
}
#[inline]
fn ff_route(kind: u8, l: &Layer, r: &Layer41, u: &State, x: &mut State) {
    match kind {
        0 => ff40::<1>(l, u, x),
        1 => ff41::<0>(&r.g, &r.d, u, x),
        2 => ff41::<1>(&r.g, &r.d, u, x),
        3 => ff41::<2>(&r.g, &r.d, u, x),
        _ => unreachable!(),
    }
}
impl Fused<'_> {
    pub fn step41(
        &self,
        ring: &Bank41,
        token: usize,
        live: &mut Live,
        first: &First,
        route: &Route41,
    ) -> State {
        let t = live.position();
        assert!(t < MAX && token < VOC);
        let entry = first.rows.get(first.map[token]);
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e
        } else {
            expand(&self.0.embedding[token * 162..][..162], &mut x)
        }
        live.tags[t] = MISS;
        for (l, (layer, bank)) in self.0.layers.iter().zip(&ring.layers).enumerate() {
            let b = l * MAX + t;
            let temp;
            let a = if let (0, Some((_, ref row))) = (l, entry) {
                row
            } else {
                temp = proj_route::<{ 3 * D }>(route.q[l], &layer.q, &bank.q, &norm(&x, &layer.an));
                &temp
            };
            let mut q: State = a[..D].try_into().unwrap();
            let key = &mut live.kv.key[b];
            key.copy_from_slice(&a[D..2 * D]);
            rotary(&mut q, key, &self.0.rot[t]);
            live.kv.value[b].copy_from_slice(&a[2 * D..]);
            let att = attention40(&q, live, first, l, t, false);
            let y = proj_route::<D>(route.o[l], &layer.o, &bank.o, &att);
            for i in 0..D {
                x[i] += y[i]
            }
            let u = norm(&x, &layer.fnorm);
            ff_route(route.ff[l], layer, bank, &u, &mut x);
        }
        live.kv.pos += 1;
        norm(&x, &self.0.output)
    }
    pub fn compare41(a: &Live, b: &Live, first: &First, t: usize) {
        a.compare(first, &b.kv, t)
    }
}
