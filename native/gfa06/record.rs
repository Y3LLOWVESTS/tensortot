use crate::{color::*, codec::{nibble,take}};

fn push(out: &mut Vec<u8>,i: usize,q: u8) {
    assert!(q < 16);
    if i%2 == 0 { out.push(q); } else { *out.last_mut().unwrap() |= q<<4; }
}
fn order(kind: usize) -> [usize;32] {
    if kind < 2 { return std::array::from_fn(|k| k); }
    let p = pairs(kind);
    std::array::from_fn(|i| if i%2 == 0 { p[i/2].0 } else { p[i/2].1 })
}
pub fn raw(q: &Grid) -> Vec<u8> {
    let mut out = vec![0];
    for (i,&v) in q.iter().enumerate() { push(&mut out,i,v); }
    out
}
pub fn encode(f: Fit,q: &Grid) -> Vec<u8> {
    // 0 is raw. Low 3 bits select family+1. Bits 3..4 hold slope+1.
    let mut out = vec![(f.kind as u8+1) | (((f.g+1) as u8)<<3)];
    if f.kind == 1 {
        out.push(f.c[0] as u8 | (((f.b+1) as u8)<<4));
    } else {
        for r in 0..8 { push(&mut out,r,f.c[r] as u8); }
    }
    let start = out.len();
    out.resize(start+96,0);
    let mut n = 0;
    let perm = order(f.kind);
    for r in 0..8 {
        for (i,&k) in perm.iter().enumerate() {
            let v = q[r*32+k];
            let d = i32::from(v) - f.at(r,k);
            let res = if d.abs() <= 3 { (d+3) as u8 } else {
                push(&mut out,n,v);
                n+=1;
                7
            };
            for p in 0..3 {
                out[start+12*r+4*p+i/8] |= ((res>>p)&1)<<(i%8);
            }
        }
    }
    assert_eq!(n,f.misses);
    out
}

// Four-input complementary field. The second half is generated from the first.
fn field(x: [i32;4]) -> [i32;16] {
    let mut t = [0;16];
    let sum = x.iter().sum::<i32>();
    for m in 1usize..8 { t[m] = t[m&(m-1)] + x[m.trailing_zeros() as usize]; }
    for m in 0..8 { t[15-m] = sum-t[m]; }
    t
}
pub fn scalar(q: &Grid,x: &[i8]) -> [i32;8] {
    std::array::from_fn(|r| (0..32).map(|k| i32::from(q[32*r+k])*i32::from(x[k])).sum())
}
pub fn decode(data: &mut &[u8],x: &[i8]) -> (Grid,[i32;8]) {
    assert_eq!(x.len(),32);
    let tag = take(data,1)[0];
    if tag == 0 {
        let packed = take(data,128);
        let q = std::array::from_fn(|i| nibble(packed,i));
        return (q,scalar(&q,x));
    }
    let kind = (tag as usize & 7)-1;
    let g = i32::from(tag>>3)-1;
    assert!(kind<4 && (-1..=1).contains(&g));
    let mut f = Fit {kind,g,..Fit::default()};
    if kind == 1 {
        let z = take(data,1)[0];
        f.b = i32::from(z>>4)-1;
        f.c = std::array::from_fn(|r| i32::from(z&15)+f.b*r as i32);
    } else {
        let c = take(data,4);
        f.c = std::array::from_fn(|r| i32::from(nibble(c,r)));
    }
    let masks = take(data,96);
    let perm = order(kind);
    let tables: [[i32;16];8] = std::array::from_fn(|j|
        field(std::array::from_fn(|i| i32::from(x[perm[4*j+i]]))));
    let a: i32 = x.iter().map(|&v| i32::from(v)).sum();
    let moment = |r| (0..32).map(|k| coord(kind,r,k)*i32::from(x[k])).sum::<i32>();
    let mut base = (f.c[0]-3)*a + g*moment(0);
    let mut dots = [0;8];
    let mut q = [0u8;256];
    let mut n = 0;
    for r in 0..8 {
        // F0 advances by b*A. The rotating field uses a tick-specific moment.
        dots[r] = if kind == 1 { base } else { (f.c[r]-3)*a + g*moment(r) };
        base += f.b*a;
        let m = &masks[12*r..][..12];
        for p in 0..3 {
            for j in 0..8 {
                dots[r] += (1<<p)*tables[j][nibble(&m[4*p..],j) as usize];
            }
        }
        for (i,&k) in perm.iter().enumerate() {
            let bit = |p: usize| i32::from((m[4*p+i/8]>>(i%8))&1);
            let res = bit(0)+2*bit(1)+4*bit(2);
            let v = f.at(r,k)-3+res;
            let value = if res == 7 {
                let original = i32::from(nibble(data,n));
                n+=1;
                dots[r] += (original-v)*i32::from(x[k]);
                original
            } else { v };
            assert!((0..16).contains(&value));
            q[32*r+k] = value as u8;
        }
    }
    take(data,n.div_ceil(2));
    (q,dots)
}
