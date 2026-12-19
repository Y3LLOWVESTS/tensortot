extern "C" {
    fn dequantize_row_q4_K(i: *const u8, o: *mut f32, n: i64);
    fn dequantize_row_q6_K(i: *const u8, o: *mut f32, n: i64);
    fn dequantize_row_q5_0(i: *const u8, o: *mut f32, n: i64);
    fn dequantize_row_q8_0(i: *const u8, o: *mut f32, n: i64);
}
pub fn compare(path: &Path) {
    let m = Model::open(path).unwrap();
    let mut counts = [0usize; 15];
    for t in &m.tensors {
        let func: unsafe extern "C" fn(*const u8, *mut f32, i64) = match t.kind {
            0 => continue,
            6 => dequantize_row_q5_0,
            8 => dequantize_row_q8_0,
            12 => dequantize_row_q4_K,
            14 => dequantize_row_q6_K,
            _ => unreachable!(),
        };
        let v = Matrix::load(&m, &t.name, t.rows, t.width);
        let mut reference = vec![0.; t.width];
        for (row, data) in t.data(&m).chunks_exact(t.stride).enumerate() {
            unsafe {
                func(data.as_ptr(), reference.as_mut_ptr(), t.width as i64);
            }
            for (i, &r) in reference.iter().enumerate() {
                let y = v.blocks[row * v.n + i / 32].at(i % 32);
                assert_eq!(r, y, "{} row {row} offset {i}", t.name);
            }
        }
        counts[t.kind as usize] += t.width * t.rows;
    }
    for k in [6, 8, 12, 14] {
        println!("kind {k} | {} weights equal", counts[k]);
    }
}
