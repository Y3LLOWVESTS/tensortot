use super::*;
fn turns(row: &[i32]) -> usize {
    let mut a = row[0];
    let mut b = row[1];
    let mut n = 0;
    for &x in &row[2..] {
        let estimate = 2 * b - a;
        let e = x - estimate;
        n += usize::from(e != 0);
        a = b;
        b = estimate + e;
        assert_eq!(b, x);
    }
    n
}
pub fn audit(m: &gguf::Model, out: &Path) {
    let mut s =
        String::from("layer\tmatrix\tblocks\tbends\tpermuted_bends\tpaired_bends\tflat_blocks\n");
    for l in 0..6 {
        for name in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            let bytes = m.get(&format!("blk.{l}.{name}.weight")).unwrap().data(m);
            assert_eq!(bytes.len() % 18, 0);
            let (mut bends, mut control, mut paired, mut flat) = (0, 0, 0, 0);
            for b in bytes.chunks_exact(18) {
                let v = blocks::codes(b);
                let n = turns(&v);
                bends += n;
                flat += usize::from(n == 0);
                let perm: [i32; 32] = std::array::from_fn(|j| v[(13 * j + 7) % 32]);
                control += turns(&perm);
                let even: [i32; 16] = std::array::from_fn(|j| v[j] + v[j + 16]);
                let odd: [i32; 16] = std::array::from_fn(|j| v[j] - v[j + 16]);
                paired += turns(&even) + turns(&odd);
            }
            writeln!(
                s,
                "{}\t{name}\t{}\t{bends}\t{control}\t{paired}\t{flat}",
                l + 1,
                bytes.len() / 18
            )
            .unwrap();
        }
    }
    fs::write(out.join("curvature.tsv"), s).unwrap();
}
