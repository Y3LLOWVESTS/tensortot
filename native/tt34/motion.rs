// Independent temporal pilot, executed only during the untimed Delta8 audit.
// Each map carries the first anchor and its partner for every input block.
// We keep the exact integer responses, never a rounded activation estimate.
#[derive(Default, Clone, Copy)]
struct Reuse34 {
    eligible: usize,
    same: usize,
    quartets: usize,
    constant: usize,
    residual: usize,
    cheap: usize,
    stride_cost: usize,
}
#[derive(Default, Clone, Copy)]
struct Memory34 {
    last: [i8; 32],
    dot: [i32; 2],
    sum: [i32; 2],
}
#[derive(Default)]
pub struct History34 {
    when: [Option<usize>; 24],
    memory: [Vec<[Memory34; 3]>; 24],
    counts: [[Reuse34; 3]; 24],
    pub table_hits: usize,
    pub checked: usize,
}
impl History34 {
    pub fn reset(&mut self) {
        self.when.fill(None);
    }
    fn visit(&mut self, t: usize, l: usize, m: usize, x: &[f32], map: &Map34, w: &Matrix) {
        let idx = 4 * l + m;
        let continuing = self.when[idx].is_some_and(|p| p + 1 == t);
        self.when[idx] = Some(t);
        let memory = &mut self.memory[idx];
        let n = x.len() / 32;
        memory.resize(n, [Memory34::default(); 3]);
        assert_eq!(
            map.data.len(),
            map.rows * n,
            "temporal pilot requires Delta8"
        );
        for (j, part) in x.chunks_exact(32).enumerate() {
            let d = quant::<3>(part);
            let p = &map.data[j * 8..][..8];
            let original = &w.data[j * 128..][..128];
            let pair = |i: usize| {
                let row = &p[i / 4].0;
                [i32::from(row[i % 4]) - 8, i32::from(row[16 + i % 4]) - 16]
            };
            for (k, c) in [&d.high, &d.low, &d.tail].into_iter().enumerate() {
                let s = &mut memory[j][k];
                let now: [i8; 32] = std::array::from_fn(|i| c.q[i / 4].to_ne_bytes()[i % 4] as i8);
                if !continuing {
                    *s = Memory34::default();
                    for i in 0..32 {
                        let a = pair(i);
                        for h in 0..2 {
                            s.sum[h] += a[h];
                            s.dot[h] += a[h] * i32::from(now[i]);
                        }
                    }
                } else {
                    let cost = &mut self.counts[idx][k];
                    cost.eligible += 1;
                    cost.same += usize::from(now == s.last);
                    cost.quartets += now
                        .chunks_exact(4)
                        .zip(s.last.chunks_exact(4))
                        .filter(|(a, b)| a == b)
                        .count();
                    let delta: [i32; 32] =
                        std::array::from_fn(|i| i32::from(now[i]) - i32::from(s.last[i]));
                    let mut hist = [0u8; 511];
                    for &v in &delta {
                        hist[(255 + v) as usize] += 1;
                    }
                    // The most frequent change minimizes nonzero point corrections.
                    // Break ties in favor of zero, then the earliest coordinate.
                    let mut jump = 0;
                    for &v in &delta {
                        if hist[(255 + v) as usize] > hist[(255 + jump) as usize] {
                            jump = v;
                        }
                    }
                    let residual = 32 - usize::from(hist[(255 + jump) as usize]);
                    cost.residual += residual;
                    cost.constant += usize::from(residual == 0 && jump != 0);
                    cost.cheap += usize::from(residual <= 8);
                    cost.stride_cost += delta
                        .chunks_exact(4)
                        .filter(|q| q.iter().any(|&v| v != jump))
                        .count();
                    for h in 0..2 {
                        s.dot[h] += jump * s.sum[h];
                    }
                    for i in 0..32 {
                        let r = delta[i] - jump;
                        if r != 0 {
                            let a = pair(i);
                            s.dot[0] += r * a[0];
                            s.dot[1] += r * a[1];
                        }
                    }
                    self.checked += 2;
                }
                s.last = now;
                let actual = [s.dot[0], s.dot[0] + s.dot[1]];
                for h in 0..2 {
                    let check: i32 = (0..32)
                        .map(|i| (i32::from(symbol34(original, h * 4, i)) - 8) * i32::from(now[i]))
                        .sum();
                    assert_eq!(actual[h],check,"carry error layer {l} projection {m} block {j} digit {k} row {} at position {t}",h*4);
                }
            }
        }
    }
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let mut s=String::from("layer\tmatrix\tdigit\trows\teligible_blocks\tidentical\tconstant_nonzero_change\tidentical_quartets\tresidual_points\tresidual_quartets\tat_most_8_points\n");
        let mut totals = [[0usize; 6]; 3];
        for (i, cs) in self.counts.iter().enumerate() {
            let rows = [3 * D, D, 2 * F, D][i % 4];
            for (j, c) in cs.iter().enumerate() {
                let a = &mut totals[j];
                for (v, z) in a.iter_mut().zip([
                    c.eligible,
                    c.same,
                    c.constant,
                    c.residual,
                    c.stride_cost,
                    c.cheap,
                ]) {
                    *v += z * rows;
                }
                writeln!(
                    s,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    i / 4,
                    KINDS34[i % 4],
                    ["high", "low", "tail"][j],
                    rows,
                    c.eligible,
                    c.same,
                    c.constant,
                    c.quartets,
                    c.residual,
                    c.stride_cost,
                    c.cheap
                )
                .unwrap();
            }
        }
        let [n, same, constant, residual, words, cheap] =
            std::array::from_fn(|i| totals.iter().map(|a| a[i]).sum::<usize>());
        assert!(n > 0 && self.checked > 0);
        let per = |count: usize| count as f64 / n as f64;
        println!("Carry pilot | {} integer updates checked | identical {:.4}% | uniform shift {:.4}% | <=8 corrections {:.3}%",self.checked,100.*per(same),100.*per(constant),100.*per(cheap));
        println!("After best constant shift | {:.2}/32 points | {:.2}/8 quartets still needed | high/low/tail {:.2}/{:.2}/{:.2} points",per(residual),per(words),totals[0][3]as f64/totals[0][0]as f64,totals[1][3]as f64/totals[1][0]as f64,totals[2][3]as f64/totals[2][0]as f64);
        s
    }
}
