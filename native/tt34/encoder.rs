// Mode 1 stores direct unsigned codes. Mode 2 stores anchors and biased
// signed differences. Mode 3 stores anchors and mod-16 differences.
// Scales stay in TT06 row order. No scale is shared between different rows.
pub const NAMES34: [&str; 4] = ["Three", "Bytes", "Delta8", "Fold4"];
const KINDS34: [&str; 4] = ["qkv", "o", "gate_up", "down"];
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Plane34([u8; 32]);
struct Map34 {
    cols: usize,
    rows: usize,
    data: Vec<Plane34>,
}
pub struct Program34 {
    mode: usize,
    maps: Vec<[Map34; 4]>,
    pub code: usize,
    pub scales: usize,
    pub pairs: usize,
    pub same: usize,
    pub small: usize,
    pub wide: usize,
    pub log: String,
}

// The anchor row and the offset row are always four output lanes apart.
// The byte address here is exactly the format written by pack_panels.
fn symbol34(panel: &[u8], row: usize, k: usize) -> u8 {
    (panel[(k % 16) / 4 * 32 + row * 4 + k % 4] >> (4 * (k / 16))) & 15
}

impl Map34 {
    fn build(w: &Matrix, cols: usize, mode: usize) -> Self {
        let n = cols / 32;
        let rows = w.scales.len() / n;
        assert!(matches!(mode, 1..=3) && (cols == D || cols == F));
        assert!(
            rows > 0
                && rows % 32 == 0
                && w.scales.len() == n * rows
                && w.data.len() == n * rows * 16
        );
        let stride = if mode == 3 { 4 } else { 8 };
        let mut data = vec![Plane34([0; 32]); rows / 8 * n * stride];
        for (tile, source) in data.chunks_exact_mut(stride).zip(w.data.chunks_exact(128)) {
            for k in 0..8 {
                for i in 0..16 {
                    let row = i / 4;
                    let col = k * 4 + i % 4;
                    let a = symbol34(source, row, col);
                    let b = symbol34(source, row + 4, col);
                    match mode {
                        1 => {
                            tile[k].0[i] = a;
                            tile[k].0[i + 16] = b;
                        }
                        2 => {
                            tile[k].0[i] = a;
                            tile[k].0[i + 16] = 16 + b - a;
                        }
                        _ => {
                            tile[k % 4].0[i + 16 * (k / 4)] = a | ((b.wrapping_sub(a) & 15) << 4);
                        }
                    }
                }
            }
        }
        Self { rows, cols, data }
    }
    // Independent inverse for setup verification only. Inference has no
    // inverse call and cannot fetch the original coefficient stream here.
    fn audit(&self, w: &Matrix, mode: usize) -> [usize; 4] {
        let mut hist = [0; 4];
        let stride = if mode == 3 { 4 } else { 8 };
        assert_eq!(self.data.len() * 128, stride * w.data.len());
        for (bi, p) in w.data.chunks_exact(128).enumerate() {
            let tile = &self.data[bi * stride..][..stride];
            for j in 0..128 {
                let (k, i) = (j / 16, j % 16);
                let (a, b) = if mode == 3 {
                    let v = tile[k % 4].0[i + 16 * (k / 4)];
                    (v & 15, ((v & 15) + (v >> 4)) & 15)
                } else {
                    let a = tile[k].0[i];
                    (
                        a,
                        if mode == 1 {
                            tile[k].0[i + 16]
                        } else {
                            a + tile[k].0[i + 16] - 16
                        },
                    )
                };
                let off = (k % 4) * 32 + i;
                assert_eq!(
                    (a, b),
                    (
                        (p[off] >> (4 * (k / 4))) & 15,
                        (p[off + 16] >> (4 * (k / 4))) & 15
                    )
                );
                let d = i16::from(b) - i16::from(a);
                hist[0] += 1;
                hist[1] += usize::from(d == 0);
                hist[2] += usize::from(d.abs() <= 1);
                hist[3] += usize::from(!(-8..=7).contains(&d));
            }
        }
        hist
    }
}
impl Program34 {
    pub fn encode(f: &Fused, mode: usize) -> Self {
        let maps =
            f.0.layers
                .iter()
                .map(|l| {
                    [
                        Map34::build(&l.q, D, mode),
                        Map34::build(&l.o, D, mode),
                        Map34::build(&l.gate, D, mode),
                        Map34::build(&l.down, F, mode),
                    ]
                })
                .collect::<Vec<_>>();
        assert_eq!(maps.len(), L);
        let code = maps
            .iter()
            .flatten()
            .map(|t| t.data.len() * std::mem::size_of::<Plane34>())
            .sum();
        Self {
            mode,
            maps,
            code,
            scales: 0,
            pairs: 0,
            same: 0,
            small: 0,
            wide: 0,
            log: String::new(),
        }
    }
    pub fn check(&mut self, f: &Fused) {
        use std::fmt::Write;
        assert!(self.log.is_empty());
        for (l, layer) in f.0.layers.iter().enumerate() {
            for (m, w) in [&layer.q, &layer.o, &layer.gate, &layer.down]
                .iter()
                .enumerate()
            {
                let a = &self.maps[l][m];
                let [n, z, s, b] = a.audit(w, self.mode);
                self.pairs += n;
                self.same += z;
                self.small += s;
                self.wide += b;
                self.scales += w.scales.len() * 4;
                writeln!(
                    self.log,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    NAMES34[self.mode],
                    l,
                    KINDS34[m],
                    a.rows,
                    a.cols,
                    w.data.len(),
                    a.data.len() * 32,
                    w.scales.len() * 4,
                    n,
                    z,
                    s,
                    b
                )
                .unwrap();
            }
        }
        assert_eq!(self.pairs * 2, L * (4 * D * D + 3 * F * D));
        assert_eq!(self.code, self.pairs * if self.mode == 3 { 1 } else { 2 });
    }
}
