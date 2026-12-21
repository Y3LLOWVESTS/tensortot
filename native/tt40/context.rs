type Tags = [usize; MAX];
const MISS: usize = usize::MAX;
#[inline]
fn resolve<'a>(first: &'a First, tags: &Tags, k: &'a Cache, j: usize) -> &'a [f32] {
    let i = tags[j];
    if i == MISS {
        &k.value[j]
    } else {
        &first.rows[i].1[2 * D..]
    }
}
include!("tagged.rs");

#[derive(Default, Clone, Copy, Debug)]
pub struct Plan {
    pub layers: [u8; L],
    pub tags: bool,
    pub prefill: bool,
    pub head: bool,
}
impl Plan {
    pub fn relay() -> Plan {
        Plan {
            layers: [1; L],
            ..Default::default()
        }
    }
}
fn close40(a: &State, b: &State, what: &str, l: usize, t: usize) {
    if let Some(j) = a
        .iter()
        .zip(b)
        .position(|(u, v)| !u.is_finite() || u.to_bits() != v.to_bits())
    {
        panic!(
            "{what} layer {l} position {t} coordinate {j} {:08x} vs {:08x}",
            a[j].to_bits(),
            b[j].to_bits()
        )
    }
}
pub struct Live {
    kv: Cache,
    tags: Tags,
}
impl Live {
    pub fn new() -> Self {
        Self {
            kv: Cache::new(),
            tags: [MISS; MAX],
        }
    }
    pub fn position(&self) -> usize {
        self.kv.pos
    }
    pub fn compare(&self, first: &First, control: &Cache, t: usize) {
        assert!(t < self.kv.pos && t < control.pos);
        for l in 0..L {
            let i = l * MAX + t;
            close40(&control.key[i], &self.kv.key[i], "K", l, t);
            let v = if l == 0 {
                resolve(first, &self.tags, &self.kv, t)
            } else {
                &self.kv.value[i]
            };
            close40(&control.value[i], v.try_into().unwrap(), "V", l, t);
        }
    }
    pub fn hits(&self) -> usize {
        self.tags[..self.kv.pos]
            .iter()
            .filter(|&&v| v != MISS)
            .count()
    }
}
#[inline]
fn attention40(
    q: &State,
    live: &Live,
    first: &First,
    layer: usize,
    t: usize,
    indirect: bool,
) -> State {
    let b = layer * MAX;
    let run = |i, out: &mut [f32]| {
        if layer == 0 && indirect {
            tagged(&live.tags, first, q, &live.kv, 0, t, i, out)
        } else {
            lanes::<0>(q, &live.kv, b, t, i, out)
        }
    };
    let mut tmp = [0.; 8 * H];
    if t < 15 {
        for (i, dst) in tmp[..D].chunks_exact_mut(H).enumerate() {
            run(i, dst)
        }
    } else {
        crate::split(&mut tmp, |start, part| {
            for (j, dst) in part.chunks_exact_mut(H).enumerate() {
                let i = start / H + j;
                if i < 6 {
                    run(i, dst)
                }
            }
        })
    }
    tmp[..D].try_into().unwrap()
}
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Frame {
    x: State,
    q: State,
    k: State,
    v: State,
}
impl Frame {
    fn empty() -> Self {
        Self {
            x: [0.; D],
            q: [0.; D],
            k: [0.; D],
            v: [0.; D],
        }
    }
    #[inline]
    fn project(
        &mut self,
        net: &Fused,
        first: &First,
        token: usize,
        t: usize,
        l: usize,
        tags: bool,
    ) {
        let layer = &net.0.layers[l];
        let cached = if l == 0 {
            first.rows.get(first.map[token])
        } else {
            None
        };
        let temp;
        let a = if let Some((e, r)) = cached {
            self.x = *e;
            r
        } else {
            if l == 0 {
                expand(&net.0.embedding[token * 162..][..162], &mut self.x)
            }
            temp = tandem::<3, { 3 * D }>(&layer.q, &norm(&self.x, &layer.an));
            &temp
        };
        self.q.copy_from_slice(&a[..D]);
        self.k.copy_from_slice(&a[D..2 * D]);
        rotary(&mut self.q, &mut self.k, &net.0.rot[t]);
        if !tags || cached.is_none() {
            self.v.copy_from_slice(&a[2 * D..])
        }
    }
    #[inline]
    fn publish(
        &self,
        live: &mut Live,
        first: &First,
        token: usize,
        t: usize,
        l: usize,
        indirect: bool,
    ) {
        live.kv.key[l * MAX + t] = self.k;
        if l == 0 {
            let tag = if indirect { first.map[token] } else { MISS };
            live.tags[t] = tag;
            if tag != MISS {
                return;
            }
        }
        live.kv.value[l * MAX + t] = self.v;
    }
    #[inline]
    fn attend(
        &mut self,
        layer: &Layer,
        live: &Live,
        first: &First,
        l: usize,
        t: usize,
        tags: bool,
    ) {
        let a = attention40(&self.q, live, first, l, t, tags);
        let y = tandem::<3, D>(&layer.o, &a);
        for i in 0..D {
            self.x[i] += y[i]
        }
    }
}

impl Fused<'_> {
    // The live single-token path keeps K and V in their ordinary caches.
    // Only layer zero may carry a reference to a frozen table value.
    #[inline]
    pub fn flow40(&self, token: usize, live: &mut Live, first: &First, p: &Plan) -> State {
        let t = live.position();
        assert!(t < MAX && token < VOC);
        let entry = first.rows.get(first.map[token]);
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e
        } else {
            expand(&self.0.embedding[token * 162..][..162], &mut x)
        }
        live.tags[t] = if p.tags { first.map[token] } else { MISS };
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX + t;
            let temp;
            let a = if let (0, Some((_, ref row))) = (l, entry) {
                row
            } else {
                temp = tandem::<3, { 3 * D }>(&layer.q, &norm(&x, &layer.an));
                &temp
            };
            let mut q: State = a[..D].try_into().unwrap();
            let key = &mut live.kv.key[b];
            key.copy_from_slice(&a[D..2 * D]);
            rotary(&mut q, key, &self.0.rot[t]);
            if l != 0 || live.tags[t] == MISS {
                live.kv.value[b].copy_from_slice(&a[2 * D..])
            }
            let att = attention40(&q, live, first, l, t, p.tags);
            let y = tandem::<3, D>(&layer.o, &att);
            for i in 0..D {
                x[i] += y[i]
            }
            let u = norm(&x, &layer.fnorm);
            routed(p.layers[l], layer, &u, &mut x);
        }
        live.kv.pos += 1;
        norm(&x, &self.0.output)
    }
    // Positions in a known prefix share the same layer. The K/V publication
    // barrier precedes attention. Each query can read only slots 0..=t.
    // No generated token is in this batch, including the last prompt token.
    pub fn start40(&self, tokens: &[usize], live: &mut Live, first: &First, plan: &Plan) {
        assert!(tokens.len() < MAX && live.position() == 0);
        if !plan.prefill || tokens.len() < 4 {
            for &tok in tokens {
                std::hint::black_box(self.flow40(tok, live, first, plan));
            }
            return;
        }
        let n = tokens.len();
        assert!(tokens.iter().all(|&v| v < VOC));
        let mut frames = vec![Frame::empty(); n.next_multiple_of(4)];
        for (l, layer) in self.0.layers.iter().enumerate() {
            crate::team::typed(&mut frames, |start, part| {
                crate::team::local(|| {
                    for (i, f) in part.iter_mut().enumerate() {
                        let t = start + i;
                        if t >= n {
                            break;
                        }
                        f.project(self, first, tokens[t], t, l, plan.tags)
                    }
                })
            });
            for (t, &id) in tokens.iter().enumerate() {
                frames[t].publish(live, first, id, t, l, plan.tags)
            }
            // After the last layer's K and V, there is no consumer for the
            // remaining prompt-only state. The first decision still runs all layers.
            if l == L - 1 {
                break;
            }
            crate::team::typed(&mut frames, |start, part| {
                crate::team::local(|| {
                    for (i, f) in part.iter_mut().enumerate() {
                        let t = start + i;
                        if t >= n {
                            break;
                        }
                        f.attend(layer, live, first, l, t, plan.tags);
                        let u = norm(&f.x, &layer.fnorm);
                        ff_control(layer, &u, &mut f.x);
                    }
                })
            });
        }
        live.kv.pos = n;
    }
}
