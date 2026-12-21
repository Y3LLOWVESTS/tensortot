// One half-tile is 16 rows x 32 codes. Each 32-byte load contains
// interleaved 01 and 23 bytes for 16 rows, in logical row order.
#[repr(C, align(32))]
#[derive(Clone)]
struct Codes35([[u8; 32]; 8]);
#[repr(C, align(32))]
#[derive(Clone)]
struct Scale35([f32; 32]);
struct Program35 {
    header: Recipe35,
    words: Vec<[Codes35; 2]>,
    raw: Vec<[u16; 32]>,
    scales: Vec<Scale35>,
}
#[inline]
fn slot35(m: u8) -> u8 {
    if m < 8 {
        m
    } else {
        m ^ 7
    }
}
fn masks35(q: [u8; 4]) -> [u8; 4] {
    std::array::from_fn(|b| (0..4).fold(0u8, |v, j| v | (((q[j] >> b) & 1) << j)))
}
impl Program35 {
    fn compile(w: &Matrix, digest: &str) -> Self {
        let header = Recipe35::new(digest);
        assert_eq!(w.data.len(), 2 * F * B35 * 18);
        assert_eq!(w.scales.len(), 2 * F * B35);
        let mut prog = Self {
            header,
            words: vec![[Codes35([[0; 32]; 8]), Codes35([[0; 32]; 8])]; TILES35],
            raw: vec![[0; 32]; TILES35],
            scales: vec![Scale35([0.; 32]); TILES35],
        };
        for (idx, block) in w.data.chunks_exact(18).enumerate() {
            let row = idx / B35;
            let t = tile35(row, idx % B35);
            let lane = row % 32;
            prog.raw[t][lane] = u16::from_le_bytes([block[0], block[1]]);
            prog.scales[t].0[lane] = scale(block);
            for g in 0..8 {
                let q = std::array::from_fn(|j| (block[2 + 4 * (g % 4) + j] >> (4 * (g / 4))) & 15);
                let [a, b, c, d] = masks35(q).map(slot35);
                let v = &mut prog.words[t][lane / 16].0[g];
                v[2 * (lane % 16)] = a | (b << 4);
                v[2 * (lane % 16) + 1] = c | (d << 4);
            }
        }
        prog.header.checksum = prog.fingerprint();
        prog
    }
    // A transient layout check, independent of the runner's input SHA-256.
    fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut feed = |b: u8| h = (h ^ u64::from(b)).wrapping_mul(1099511628211);
        for pair in &self.words {
            for half in pair {
                for &b in half.0.iter().flatten() {
                    feed(b);
                }
            }
        }
        for &bits in self.raw.iter().flatten() {
            for b in bits.to_le_bytes() {
                feed(b);
            }
        }
        h
    }
    fn verify(&self, raw: &Matrix) {
        let mut control = Recipe35::new(MODEL35);
        control.checksum = self.fingerprint();
        assert_eq!(
            self.header, control,
            "TT35 layout metadata or payload changed"
        );
        assert_eq!(self.words.len(), TILES35);
        assert_eq!(self.raw.len(), TILES35);
        assert_eq!(self.scales.len(), TILES35);
        assert_eq!(std::mem::size_of_val(&self.words[..]), self.header.code_len);
        assert_eq!(std::mem::size_of_val(&self.raw[..]), self.header.half_len);
        assert_eq!(raw.data.len(), 2 * F * B35 * 18);
        for t in 0..TILES35 {
            let side = t % 2;
            let b = (t / 2) % B35;
            let stripe = t / (2 * B35);
            for lane in 0..32 {
                let row = side * F + stripe * 32 + lane;
                let id = row * B35 + b;
                let p = &raw.data[id * 18..][..18];
                assert_eq!(
                    self.raw[t][lane].to_le_bytes(),
                    p[..2],
                    "scale row {row} block {b}"
                );
                assert_eq!(
                    self.scales[t].0[lane].to_bits(),
                    raw.scales[id].to_bits(),
                    "expanded scale row {row} block {b}"
                );
                let centered = blocks::codes(p);
                for j in 0..32 {
                    let v = &self.words[t][lane / 16].0[j / 4];
                    let mut q = 0i32;
                    for bit in 0..4 {
                        let byte = v[2 * (lane % 16) + bit / 2];
                        let slot = (byte >> (4 * (bit % 2))) & 15;
                        let addr = if slot < 8 { slot } else { 23 - slot };
                        q |= i32::from((addr >> (j % 4)) & 1) << bit;
                    }
                    assert_eq!(q - 8, centered[j], "inverse row {row} block {b} input {j}");
                }
            }
        }
    }
    fn view(&self) -> View35<'_> {
        View35 {
            words: &self.words,
            scales: &self.scales,
        }
    }
}
// No source coefficients, inverse, or file access in the timed product.
#[derive(Clone, Copy)]
struct View35<'a> {
    words: &'a [[Codes35; 2]],
    scales: &'a [Scale35],
}
