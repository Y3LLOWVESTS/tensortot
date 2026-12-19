// Exact i16 × i16 bank probe. Inputs are peak-normalized to +/-127 by the adapter.
use super::{
    paths::{bank, D, R},
    vision::{H, U},
};
use std::{fmt::Write, hint::black_box, time::Instant};
const M: usize = 2 * R;
type X = [i16; D];
type Z = [i32; M];
struct Basis {
    waves: Vec<i16>,
    map: Vec<u16>,
    expanded: Vec<X>,
    phase_bytes: Vec<[u8; D]>,
    holes: Vec<u8>,
    recipes: Vec<(u16, u16)>,
}
impl Basis {
    fn new(mapped: &[X]) -> Self {
        assert_eq!(mapped.len(), M);
        let mut b = Self {
            waves: vec![],
            map: vec![],
            expanded: mapped.to_vec(),
            phase_bytes: Vec::new(),
            holes: Vec::new(),
            recipes: vec![],
        };
        for side in 0..2 {
            for (i, w) in bank("orbit", side).iter().enumerate() {
                let k = ((i % 4) * 2 + side) as u32;
                let start = H
                    .wrapping_mul(k)
                    .wrapping_add(H)
                    .wrapping_add(if i % 8 >= 4 { H / 2 } else { 0 });
                b.recipes
                    .push(((start >> 16) as u16, ((3 * k + 3) * (U >> 16)) as u16));
                let y = &mapped[side * R + i];
                let mut cols: Vec<_> = (0..D).filter(|&j| y[j] != 0).collect();
                cols.sort_by_key(|&j| y[j].abs());
                // Equal magnitudes are interchangeable if the flip is stored.
                for &a in w.iter().filter(|&&v| v != 0) {
                    let pos = cols
                        .iter()
                        .position(|&j| y[j].abs() as i32 == a.abs())
                        .unwrap();
                    let idx = cols.remove(pos);
                    let flip = (a.signum() != y[idx].signum() as i32) as u16;
                    b.map.push((idx as u16) | (flip << 15));
                    b.waves.push(a as i16);
                }
                assert!(cols.is_empty());
            }
        }
        assert_eq!(b.waves.len(), 4608);
        let ramp: [i16; 256] = std::array::from_fn(|p| super::vision::tri((p as u32) << 24) as i16);
        for row in mapped {
            let hole = ramp.iter().position(|x| !row.contains(x)).unwrap() as u8;
            let codes = std::array::from_fn(|j| {
                if row[j] == 0 {
                    hole
                } else {
                    ramp.iter().position(|&x| x == row[j]).unwrap() as u8
                }
            });
            for j in 0..D {
                assert_eq!(
                    row[j],
                    if codes[j] == hole {
                        0
                    } else {
                        ramp[usize::from(codes[j])]
                    }
                );
            }
            b.phase_bytes.push(codes);
            b.holes.push(hole);
        }
        b
    }
    fn contiguous<const BYTE: bool>(&self, x: &X) -> Z {
        use std::arch::x86_64::*;
        // Each backing array has exactly 288 elements. No padding or input gather.
        std::array::from_fn(|i| unsafe {
            let mut sum = _mm256_setzero_si256();
            let sentinel = _mm256_set1_epi16(self.holes[i] as i16);
            for j in (0..D).step_by(16) {
                let v = _mm256_loadu_si256(x.as_ptr().add(j).cast());
                let w = if BYTE {
                    let p = _mm256_cvtepu8_epi16(_mm_loadu_si128(
                        self.phase_bytes[i].as_ptr().add(j).cast(),
                    ));
                    let q = _mm256_slli_epi16::<8>(p);
                    let folded = _mm256_min_epu16(q, _mm256_xor_si256(q, _mm256_set1_epi16(-1)));
                    let w =
                        _mm256_sub_epi16(_mm256_slli_epi16::<1>(folded), _mm256_set1_epi16(32767));
                    _mm256_andnot_si256(_mm256_cmpeq_epi16(p, sentinel), w)
                } else {
                    _mm256_loadu_si256(self.expanded[i].as_ptr().add(j).cast())
                };
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(v, w));
            }
            let mut lanes = [0i32; 8];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
            lanes.iter().sum()
        })
    }
    fn line<const PHASE: bool>(&self, x: &X) -> Z {
        use std::arch::x86_64::*;
        let mut base = 0;
        assert_eq!(self.waves.len(), 4608);
        // 128*32767*127 < 2^30. Each load stays inside the 32 or 128 element segment.
        std::array::from_fn(|i| unsafe {
            let start = i % R / 8 * 128;
            let n = (D - start).min(128);
            let (p, s) = self.recipes[i];
            let step = _mm256_set1_epi16(s as i16);
            let mut q = _mm256_add_epi16(
                _mm256_set1_epi16(p as i16),
                _mm256_mullo_epi16(
                    step,
                    _mm256_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
                ),
            );
            let mut acc = _mm256_setzero_si256();
            for j in (0..n).step_by(16) {
                let v = _mm256_loadu_si256(x.as_ptr().add(start + j).cast());
                let w = if PHASE {
                    let fold = _mm256_min_epu16(q, _mm256_xor_si256(q, _mm256_set1_epi16(-1)));
                    q = _mm256_add_epi16(q, _mm256_slli_epi16::<4>(step));
                    _mm256_sub_epi16(_mm256_slli_epi16::<1>(fold), _mm256_set1_epi16(32767))
                } else {
                    _mm256_loadu_si256(self.waves.as_ptr().add(base + j).cast())
                };
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, w));
            }
            base += n;
            let mut z = [0i32; 8];
            _mm256_storeu_si256(z.as_mut_ptr().cast(), acc);
            z.iter().sum()
        })
    }
    fn expanded(&self, x: &X) -> Z {
        std::array::from_fn(|i| {
            x.iter()
                .zip(&self.expanded[i])
                .map(|(&v, &w)| i32::from(v) * i32::from(w))
                .sum()
        })
    }
    fn sparse<const MAP: bool, const PHASE: bool>(&self, x: &X) -> Z {
        let mut base = 0;
        std::array::from_fn(|i| {
            let start = i % R / 8 * 128;
            let n = (D - start).min(128);
            let (p, s) = self.recipes[i];
            let mut total = 0i32;
            for j in 0..n {
                let value = if MAP {
                    let m = self.map[base + j];
                    let v = i32::from(x[usize::from(m & 511)]);
                    if m >> 15 == 1 {
                        -v
                    } else {
                        v
                    }
                } else {
                    i32::from(x[start + j])
                };
                let w = if PHASE {
                    let t = p.wrapping_add(s.wrapping_mul(j as u16 + 1));
                    2 * i32::from(t.min(!t)) - 32767
                } else {
                    i32::from(self.waves[base + j])
                };
                total += value * w;
            }
            base += n;
            total
        })
    }
}
pub fn measure(mapped: &[X], xs: &[X], table: &mut String) {
    for x in xs {
        assert!(x.iter().all(|&v| (-127..=127).contains(&v)));
    }
    let b = Basis::new(mapped);
    for x in xs {
        assert_eq!(b.sparse::<false, false>(x), b.sparse::<false, true>(x));
        assert_eq!(b.sparse::<false, false>(x), b.line::<false>(x));
        assert_eq!(b.line::<true>(x), b.line::<false>(x));
        assert_eq!(b.expanded(x), b.sparse::<true, false>(x));
        assert_eq!(b.expanded(x), b.sparse::<true, true>(x));
        assert_eq!(b.expanded(x), b.contiguous::<true>(x));
        assert_eq!(b.expanded(x), b.contiguous::<false>(x));
    }
    type Op = fn(&Basis, &X) -> Z;
    let variants: [(&str, usize, Op); 6] = [
        ("regular_table", 9216, Basis::line::<false>),
        ("regular_phase", 192, Basis::line::<true>),
        ("mapped_table", 18432, Basis::sparse::<true, false>),
        ("mapped_phase", 9408, Basis::sparse::<true, true>),
        ("mapped_expanded", 27648, Basis::contiguous::<false>),
        ("mapped_byte", 13872, Basis::contiguous::<true>),
    ];
    for r in 0..6 {
        for j in 0..6 {
            let (name, bytes, op) = variants[(r + j) % 6];
            let start = Instant::now();
            for _ in 0..4 {
                for x in xs {
                    black_box(op(black_box(&b), black_box(x)));
                }
            }
            let ns = start.elapsed().as_nanos();
            writeln!(table, "{name}\t{bytes}\t{r}\t{}\t{ns}", 4 * xs.len()).unwrap();
        }
    }
}
