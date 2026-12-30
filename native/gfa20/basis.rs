use std::io::{BufReader, Read};
use std::fs::File;

fn word(h: &[u8]) -> usize {
    u32::from_le_bytes(h[..4].try_into().unwrap()) as usize
}

// Exact single-atom factorization of each 256-code block. A fixed dictionary
// of the first four columns at that block, sign +/-1 or zero, plus residual.
// Reserve four bytes per target for its own scale. Count actual nonzero
// corrections, never assume that sparse gathers are as cheap as SIMD.
fn main() {
    let mut f = BufReader::new(File::open(std::env::args().nth(1).unwrap()).unwrap());
    let mut blocks = 0u64;
    let mut atoms = 0u64;
    let mut exact = 0u64;
    let mut residual = 0u64;
    let mut small = 0u64;
    let mut layers = [false; 64];
    loop {
        let mut h = [0u8;16];
        if f.read(&mut h[..1]).unwrap()==0 { break; }
        f.read_exact(&mut h[1..]).unwrap();
        let nb=word(&h[4..]);
        assert!((1..=128).contains(&nb));
        layers[word(&h[8..])]=true;
        let row=nb*match word(&h) {4=>144,6=>210,_=>panic!("sample format")};
        let mut weights=vec![0;row*8];
        f.read_exact(&mut weights).unwrap();
        let mut x=vec![0u8;32*nb*292];
        f.read_exact(&mut x).unwrap();
        for b in 0..nb {
            let codes=|j:usize| {
                let at=(j*nb+b)*292+4;
                &x[at..at+256]
            };
            blocks+=32;
            atoms+=4;
            for j in 4..32 {
                let target=codes(j);
                let mut best=(target.iter().filter(|&&v|v!=0).count(),0usize,0i16);
                for k in 0..4 {
                    for sign in [1i16,-1] {
                        let count=target.iter().zip(codes(k)).filter(|(x,y)|
                            (**x as i8 as i16)!=sign*(**y as i8 as i16)).count();
                        if count<best.0 {best=(count,k,sign);}
                    }
                }
                exact+=u64::from(best.0==0);
                small+=u64::from(best.0<=32);
                let mut nz=0;
                for (&v,&a) in target.iter().zip(codes(best.1)) {
                    let base=best.2*(a as i8 as i16);
                    let r=(v as i8 as i16)-base;
                    let stored=r.to_le_bytes();
                    assert_eq!((base+i16::from_le_bytes(stored)) as i8 as u8,v);
                    nz+=usize::from(r!=0);
                }
                assert_eq!(best.0,nz);
                residual+=nz as u64;
            }
        }
    }
    assert!(blocks>atoms && layers[0] && layers[31] && layers[63]);
    let targets=blocks-atoms;
    let work=(atoms*256+residual)*10000/(blocks*256);
    println!("blocks={blocks} basis={atoms} exact_codes={exact}/{targets} sparse32={small}/{targets} residual_nz={residual}/{} ideal_work={}.{:02}% codes_checked",targets*256,work/100,work%100);
}
