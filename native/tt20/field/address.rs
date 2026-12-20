// The inference adapter reads Q4 weights once to compile first-layer
// attention affinities. The Q32 field stays in the original TT16 module.
const SLOTS20: usize = 256;
const WIDTH20: usize = 16;
pub struct Address {
    map: Vec<usize>,
    raw: Vec<[i16; 8]>,
    orbit: Vec<[i16; 8]>,
    shifted: Vec<[i16; 8]>,
}
impl Fused<'_> {
    pub fn addresses(&self, counts: &[usize]) -> Address {
        use crate::field::{weights, Map};
        let mut ids: Vec<usize> = (0..VOC).collect();
        ids.sort_unstable_by_key(|&i| (std::cmp::Reverse(counts[i]), i));
        ids.truncate(SLOTS20);
        let mut map = vec![SLOTS20; VOC];
        let mut keys = vec![[0.; D]; SLOTS20];
        let mut queries = keys.clone();
        for (i, &id) in ids.iter().enumerate() {
            map[id] = i;
            let mut x = [0.; D];
            expand(&self.0.embedding[id * 162..][..162], &mut x);
            let layer = &self.0.layers[0];
            let z = mul::<{ 3 * D }>(&layer.q, &norm(&x, &layer.an));
            queries[i].copy_from_slice(&z[..D]);
            keys[i].copy_from_slice(&z[D..2 * D]);
        }
        let mut raw = vec![[0i16; 8]; SLOTS20 * WIDTH20 * SLOTS20];
        let mut orbit = raw.clone();
        let mut shifted = raw.clone();
        let mut worst = 0f32;
        let mut n = 0;
        for (iq, q) in queries.iter().enumerate() {
            for lag in 1..=WIDTH20 {
                // Compute parity components of the same paired rotation as Dense.
                let mut even = [0.; D];
                let mut odd = [0.; D];
                let mut rotated = [0.; D];
                for j in (0..D).step_by(2) {
                    let (s, c) = self.0.rot[lag][(j % H) / 2];
                    even[j] = c * q[j];
                    even[j + 1] = c * q[j + 1];
                    odd[j] = -s * q[j + 1];
                    odd[j + 1] = s * q[j];
                    rotated[j] = even[j] + odd[j];
                    rotated[j + 1] = even[j + 1] + odd[j + 1];
                }
                let a = weights(Map::Orbit, lag - 1);
                let b = weights(Map::Shift, lag - 1);
                for (ik, k) in keys.iter().enumerate() {
                    let idx = (iq * WIDTH20 + lag - 1) * SLOTS20 + ik;
                    for head in 0..6 {
                        let at = head * H;
                        let score =
                            |v: &State| dot(&v[at..at + H], &k[at..at + H]) / (H as f32).sqrt();
                        let e = score(&even);
                        let o = score(&odd);
                        if iq % 17 == 0 && ik % 19 == 0 {
                            let delta = (score(&rotated) - (e + o)).abs();
                            worst = worst.max(delta);
                            assert!(delta < 0.001);
                            n += 1;
                        }
                        let code = |x: f32| (x * 256.).round().clamp(-32767., 32767.) as i16;
                        let modulated = |w: &[i16; 8]| {
                            let j = 2 + 2 * (head % 3);
                            let left = w[j] as f32;
                            let right = w[j + 1] as f32;
                            code(e + o + ((left + right) * e + (left - right) * o) / 512.)
                        };
                        raw[idx][head] = code(e + o);
                        orbit[idx][head] = modulated(&a);
                        shifted[idx][head] = modulated(&b);
                    }
                }
            }
        }
        println!(
            "QK | {n} paired rotation checks | max difference {worst:.7} | {} bytes per map",
            raw.len() * 16
        );
        Address {
            map,
            raw,
            orbit,
            shifted,
        }
    }
}
impl Address {
    pub fn locate(&self, p: &[usize], mode: usize) -> [usize; 6] {
        let t = *p.last().unwrap();
        let q = self.map[t];
        let mut chosen = [32000; 6];
        if q == SLOTS20 {
            return chosen;
        }
        let tab = match mode {
            1 => &self.raw,
            2 => &self.orbit,
            3 => &self.shifted,
            _ => unreachable!(),
        };
        let mut best = [i16::MIN; 6];
        for (j, &id) in p.iter().rev().skip(1).take(WIDTH20).enumerate() {
            let k = self.map[id];
            if k == SLOTS20 {
                continue;
            }
            let v = tab[(q * WIDTH20 + j) * SLOTS20 + k];
            for h in 0..6 {
                if v[h] > best[h] {
                    best[h] = v[h];
                    chosen[h] = id;
                }
            }
        }
        chosen
    }
}
