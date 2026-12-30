use std::{
    env,
    fs::{self, File},
    os::unix::fs::FileExt,
    time::Instant,
};
mod vision;
const B: usize = 26;
const LOW: u32 = 1 << 23;
const MASK: u32 = 4095;
const ROW: usize = 6656;

fn sample(f: &File, inv: &str, name: &str) -> (Vec<u8>, Vec<u8>) {
    let line = inv
        .lines()
        .find(|v| v.split('\t').next() == Some(name))
        .unwrap();
    let c: Vec<_> = line.split('\t').collect();
    assert_eq!((&c[1], &c[2]), (&"Q4_K", &"6656x19968"));
    let start: u64 = c[3].parse().unwrap();
    let mut out = Vec::new();
    let mut headers = Vec::new();
    for i in 0..16 {
        let mut rows = vec![0; 8 * B * 144];
        let first = (i * 1248 + 317) as u64;
        f.read_exact_at(&mut rows, start + first * (B * 144) as u64)
            .unwrap();
        for b in rows.chunks_exact(144) {
            let z = b[8] & 63;
            let mut header = [0u8; 16];
            header[..4].copy_from_slice(&b[..4]);
            header[4..8].fill(1);
            header[8..12].fill(z | ((z >> 4) << 6));
            header[12..16].fill(1 | ((z & 15) << 4));
            assert_eq!(header, &b[..16], "non-uniform, retain original");
            headers.extend_from_slice(&b[..4]);
            headers.push(z);
            for group in b[16..].chunks_exact(32) {
                out.extend(group.iter().map(|&x| x & 15));
                out.extend(group.iter().map(|&x| x >> 4));
                let p = out.len() - 64;
                for j in 0..32 {
                    assert_eq!(group[j], out[p + j] | out[p + j + 32] << 4);
                }
            }
        }
    }
    (out, headers)
}

#[derive(Clone, Copy, Default)]
struct Table {
    start: [u32; 16],
    freq: [u32; 16],
}
fn table(a: &[u8], c: &[u8], n: usize) -> Vec<Table> {
    let mut cnt = vec![[0u64; 16]; n];
    for (&q, &k) in a.iter().zip(c) {
        cnt[k as usize][q as usize] += 1;
    }
    cnt.iter()
        .map(|v| {
            let tot = v.iter().sum::<u64>().max(1);
            let mut t = Table::default();
            let mut r = [0; 16];
            for j in 0..16 {
                t.freq[j] = 1 + (4080 * v[j] / tot) as u32;
                r[j] = 4080 * v[j] % tot;
            }
            if v.iter().sum::<u64>() == 0 {
                t.freq.fill(256);
            }
            for _ in t.freq.iter().sum::<u32>()..4096 {
                let j = (0..16).max_by_key(|&j| r[j]).unwrap();
                t.freq[j] += 1;
                r[j] = 0;
            }
            for j in 1..16 {
                t.start[j] = t.start[j - 1] + t.freq[j - 1];
            }
            assert_eq!(t.start[15] + t.freq[15], 4096);
            t
        })
        .collect()
}
// A 16-byte framing record, then all probabilities, compact headers and a byte-rANS stack.
// Context assignment is fixed by mode. Cross-tensor reference costs are reported separately.
fn trial(a: &[u8], h: &[u8], ctx: &[u8], n: usize, mode: u8) -> (usize, u128) {
    let split = a.len() / 2;
    assert_eq!(ctx.len(), a.len());
    let t = table(&a[..split], &ctx[..split], n);
    let mut buf = Vec::from(*b"G11A");
    buf.extend([mode, n as u8, 0, 0]);
    buf.extend((split as u64).to_le_bytes());
    for row in &t {
        for f in row.freq {
            buf.extend((f as u16).to_le_bytes());
        }
    }
    buf.extend(&h[h.len() / 2..]);
    let mut x = LOW;
    for i in (split..a.len()).rev() {
        let row = t[ctx[i] as usize];
        let j = a[i] as usize;
        let f = row.freq[j];
        while x >= ((LOW >> 12) << 8) * f {
            buf.push(x as u8);
            x >>= 8;
        }
        x = ((x / f) << 12) + (x % f) + row.start[j];
    }
    buf.extend(x.to_le_bytes());
    let len = buf.len();
    let mut decoded = vec![0u8; split];
    let timer = Instant::now();
    let mut lut = vec![(0u32, 0u32, 0u8); 4096 * n];
    for (k, row) in buf[16..16 + n * 32].chunks_exact(32).enumerate() {
        let mut offset = 0;
        for (j, p) in row.chunks_exact(2).enumerate() {
            let f = u16::from_le_bytes([p[0], p[1]]) as usize;
            lut[k * 4096 + offset..k * 4096 + offset + f].fill((offset as u32, f as u32, j as u8));
            offset += f;
        }
        assert_eq!(offset, 4096);
    }
    assert_eq!(
        &buf[16 + n * 32..16 + n * 32 + h.len() / 2],
        &h[h.len() / 2..]
    );
    let mut pos = len - 4;
    let mut state = u32::from_le_bytes(buf[pos..].try_into().unwrap());
    for i in 0..split {
        let c = if mode == 7 {
            if i % 256 < 128 {
                16
            } else {
                decoded[i - 128]
            }
        } else if mode == 0 {
            0
        } else {
            ctx[split + i]
        };
        let slot = state & MASK;
        let (s, f, j) = lut[(c as usize) * 4096 + slot as usize];
        decoded[i] = j;
        state = (state >> 12) * f + (slot - s);
        while state < LOW {
            pos -= 1;
            state = (state << 8) + buf[pos] as u32;
        }
    }
    let us = timer.elapsed().as_micros();
    assert_eq!(pos, 16 + n * 32 + h.len() / 2);
    assert_eq!(state, LOW);
    assert_eq!(decoded, &a[split..]);
    (len, us)
}
fn main() {
    vision::verify();
    let args: Vec<_> = env::args().collect();
    let f = File::open(&args[1]).unwrap();
    let inv = fs::read_to_string(&args[2]).unwrap();
    let mut report = String::from("layer\tcontext\tstored_B\treference_B\tdecode_us\n");
    let mut totals = [0usize; 8];
    for l in [0, 25, 50] {
        let (a, h) = sample(&f, &inv, &format!("blk.{l}.ffn_up.weight"));
        let (g, _) = sample(&f, &inv, &format!("blk.{l}.ffn_gate.weight"));
        let (b, _) = sample(&f, &inv, &format!("blk.{}.ffn_up.weight", l + 1));
        let raw = a.len() / 512 * 144 / 2;
        let half = a.len() / 2;
        let mut contexts = vec![vec![0u8; a.len()]; 8];
        let mut phase = [0; 256];
        for j in 0..128u32 {
            let angle = vision::angle(j + 1);
            let offset = vision::U.wrapping_mul(129 + j);
            for k in 0..2 {
                let w = vision::wave(angle.wrapping_add(vision::H * k), 1, j + 1, offset);
                phase[(j + 128 * k) as usize] = ((w + 32767) >> 13) as u8;
            }
        }
        for i in 0..a.len() {
            let shifted = (i / half) * half + (i % half + 17 * ROW) % half;
            contexts[1][i] = phase[i % 256];
            contexts[2][i] = phase[((i % 256) * 137 + 41) % 256];
            contexts[3][i] = g[i];
            contexts[4][i] = g[shifted];
            contexts[5][i] = b[i];
            contexts[6][i] = b[shifted];
            // The first half-turn is unconditional. The second uses a previously decoded nibble.
            contexts[7][i] = if i % 256 < 128 { 16 } else { a[i - 128] };
        }
        for (j, (name, n)) in [
            ("plain", 1),
            ("frustum", 8),
            ("scrambled", 8),
            ("gate", 16),
            ("rot_gate", 16),
            ("layer", 16),
            ("rot_layer", 16),
            ("opposite", 17),
        ]
        .iter()
        .enumerate()
        {
            let (len, us) = trial(&a, &h, &contexts[j], *n, j as u8);
            totals[j] += len;
            let reference = if (3..=6).contains(&j) { raw } else { 0 };
            report.push_str(&format!("{l}\t{name}\t{len}\t{reference}\t{us}\n"));
        }
    }
    fs::write(&args[3], report).unwrap();
    println!("FIELDS | 3 held-out up slices | raw {} B | plain {} | phase {}/scrambled {} | opposite {} | byte checks PASS",3*64*B*144,totals[0],totals[1],totals[2],totals[7]);
    println!("PAIRS  | target B aligned/rotated | gate {}/{} | next layer {}/{} | reference adds {} B each",totals[3],totals[4],totals[5],totals[6],3*64*B*144);
}
