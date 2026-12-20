// Extension of the frozen TT16 compiler, internal to the inference adapter.
type ShortRow = [i16; N];
pub struct PackedOrbit {
    base: ShortRow,
    rows: Vec<ShortRow>,
    scale: f32,
    error: f32,
}
impl Tables {
    pub fn signature(&self, h: &Trail) -> [usize; LAGS] {
        h.0.map(|id| self.slots[id])
    }
    pub fn pack19(&self) -> PackedOrbit {
        let peak = |a: &Row| a.iter().fold(0f64, |v, &x| v.max((x as f64).abs()));
        let tab = &self.tables[0];
        let total = peak(&self.base)
            + (0..LAGS)
                .map(|i| {
                    tab.iter()
                        .skip(i)
                        .step_by(LAGS)
                        .map(peak)
                        .fold(0f64, f64::max)
                })
                .sum::<f64>();
        assert!(total > 0. && total.is_finite());
        let scale = (32700. / total).floor().min(1048576.) as f32;
        assert!(scale >= 1.);
        let pack = |x: &Row| x.map(|v| ((v as f64) * (scale as f64)).round() as i16);
        let rows: Vec<_> = tab.iter().map(pack).collect();
        let base = pack(&self.base);
        let bound = |v: &ShortRow| v.iter().map(|&x| (x as i32).abs()).max().unwrap();
        let max_sum = bound(&base)
            + (0..LAGS)
                .map(|i| rows.iter().skip(i).step_by(LAGS).map(bound).max().unwrap())
                .sum::<i32>();
        assert!(max_sum <= 32767);
        // Two scores, each with 17 nearest-integer roundings, plus
        // guard space for FP32 accumulation, subtraction and rescaling.
        let error = (LAGS + 2) as f32 / scale + 0.00001 * (1. + total as f32);
        println!("Packed Orbit | {} bytes | scale {scale} | max absolute sum {max_sum} | gap guard {error:.6}",rows.len()*N*2);
        PackedOrbit {
            base,
            rows,
            scale,
            error,
        }
    }
}
impl PackedOrbit {
    #[inline(always)]
    fn peak(y: &ShortRow) -> i16 {
        let mut lane = [i16::MIN; 16];
        for r in y.chunks_exact(16) {
            for i in 0..16 {
                lane[i] = lane[i].max(r[i]);
            }
        }
        lane.into_iter().max().unwrap()
    }
    pub fn predict(&self, f: &Tables, h: &Trail) -> (usize, f32, f32) {
        let mut y = self.base;
        for (i, s) in f.signature(h).into_iter().enumerate() {
            let w = &self.rows[s * LAGS + i];
            for j in 0..N {
                y[j] = y[j].wrapping_add(w[j]);
            }
        }
        let a = Self::peak(&y);
        let j = y.iter().position(|&v| v == a).unwrap();
        y[j] = i16::MIN;
        let gap = (i32::from(a) - i32::from(Self::peak(&y))) as f32 / self.scale;
        (f.ids[j], gap, self.error)
    }
}
