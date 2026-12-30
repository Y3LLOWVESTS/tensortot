use std::{env, fs, path::Path};
const LANES: usize = 8;
const WIDTH: usize = 6656;
const BLOCK: usize = 256;
const QB: usize = 292;
const NB: usize = WIDTH / BLOCK;
fn main() {
    let d = env::args_os().nth(1).expect("trace directory");
    let d = Path::new(&d);
    let f = fs::read(d.join("activations.f32")).unwrap();
    let q = fs::read(d.join("activations.q8k")).unwrap();
    let steps = f.len() / (LANES * WIDTH * 4);
    assert!((2..=9).contains(&steps));
    assert_eq!(f.len(), steps * LANES * WIDTH * 4);
    assert_eq!(q.len(), steps * LANES * NB * QB);
    let mut codes = Vec::with_capacity(steps * LANES * WIDTH);
    let mut keep = 0;
    let mut delta = 0;
    let mut full = 0;
    let mut scale_same = 0;
    let mut exact_blocks = 0;
    let mut union = NB;
    let mut changed_elements = 0;
    for t in 0..steps {
        let mut touched = [false; NB];
        for l in 0..LANES {
            for b in 0..NB {
                let i = ((t * LANES + l) * NB + b) * QB;
                let x = &q[i..i + QB];
                let scale = f32::from_le_bytes(x[..4].try_into().unwrap());
                assert!(scale.is_finite());
                let v = &x[4..260];
                codes.extend_from_slice(v);
                let start = ((t * LANES + l) * NB + b) * BLOCK * 4;
                for (k, a) in f[start..start + BLOCK * 4].chunks_exact(4).enumerate() {
                    let a = f32::from_le_bytes(a.try_into().unwrap());
                    assert!(a.is_finite());
                    let approx = f64::from(scale) * f64::from(v[k] as i8);
                    let tol = f64::from(scale.abs()) * 1.01 + f64::from(a.abs()) * 1e-6;
                    assert!((f64::from(a) - approx).abs() <= tol, "Q8_K code/scale inconsistent");
                }
                if scale != 0.0 {
                    for g in 0..16 {
                        let sum: i16 = v[g*16..(g+1)*16].iter().map(|&a| i16::from(a as i8)).sum();
                        assert_eq!(sum, i16::from_le_bytes(x[260+g*2..262+g*2].try_into().unwrap()));
                    }
                }
                if t == 0 { continue; }
                let p = i - LANES * NB * QB;
                let n = v.iter().zip(&q[p+4..p+260]).filter(|(a,b)| a != b).count();
                let stable = x[..4] == q[p..p+4];
                scale_same += usize::from(stable);
                changed_elements += n;
                if n == 0 {
                    keep += 1;
                    exact_blocks += usize::from(stable);
                } else {
                    touched[b] = true;
                    if n <= 8 { delta += 1; } else { full += 1; }
                }
            }
        }
        if t > 0 { union += touched.iter().filter(|&&v| v).count(); }
    }
    let total = (steps-1)*LANES*NB;
    assert_eq!(keep+delta+full,total);
    fs::write(d.join("trace.i8"), codes).unwrap();
    println!("GFA08 | steps={steps} lanes={LANES} width={WIDTH} | code-only replay");
    println!("Transitions | unchanged={keep}/{total} delta_1_to_8={delta} rebuild={full} changed_elements={changed_elements}");
    println!("Scales | bit_equal={scale_same}/{total} | codes_and_scale_equal={exact_blocks}/{total}");
    println!("Combined predicted visits | {} / {} packed | {} shared8", union*256, steps*LANES*NB*256, steps*NB*256);
}
