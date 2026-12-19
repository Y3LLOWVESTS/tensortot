// Isolates row reuse by running both sides through the same integer projection.
// This is not the native llama.cpp Q8_0 kernel.
use crate::{blocks::half_units, gguf::Model};
use std::{collections::HashMap, hint::black_box, time::Instant};

fn project(rows: &[u8], x: &[i8], dst: &mut [i128]) {
    let stride = x.len() / 32 * 34;
    assert_eq!(dst.len() * stride, rows.len());
    for (i, w) in rows.chunks_exact(stride).enumerate() {
        let mut y = 0i128;
        for (b, g) in w.chunks_exact(34).zip(x.chunks_exact(32)) {
            let mut d = 0i32;
            for j in 0..32 {
                d += i32::from(b[2 + j] as i8) * i32::from(g[j])
            }
            y += half_units(b) * i128::from(d);
        }
        dst[i] = y;
    }
}
fn restore(values: &[i128], ids: &[u16], dst: &mut [i128]) {
    assert_eq!(ids.len(), dst.len());
    for (v, &id) in dst.iter_mut().zip(ids) {
        *v = values[usize::from(id)]
    }
}
fn measure(mut apply: impl FnMut(&[i8]), inputs: &[Vec<i8>]) -> u128 {
    let now = Instant::now();
    for x in inputs {
        apply(black_box(x));
    }
    now.elapsed().as_nanos() / inputs.len() as u128
}
pub fn time(model: &Model) {
    let t = model.get("output.weight").expect("need explicit output");
    assert_eq!((t.kind, t.width, t.rows), (8, 288, 32000));
    let all = t.data(model);
    let start = Instant::now();
    let mut packed = Vec::new();
    let mut map = Vec::with_capacity(t.rows);
    let mut positions = HashMap::new();
    for w in all.chunks_exact(t.stride) {
        map.push(*positions.entry(w).or_insert_with(|| {
            let id = u16::try_from(packed.len() / t.stride).unwrap();
            packed.extend_from_slice(w);
            id
        }));
    }
    drop(positions);
    let setup_ns = start.elapsed().as_nanos();
    let inputs: Vec<Vec<i8>> = (0..8)
        .map(|k| {
            (0..t.width)
                .map(|j| (((j * 29 + j * 13 / 7 + 71 + k * 37) % 255) as i32 - 127) as i8)
                .collect()
        })
        .collect();
    let mut ref_y = vec![0; t.rows];
    let mut got = vec![0; t.rows];
    let mut tmp = vec![0; packed.len() / t.stride];
    for x in &inputs {
        project(all, x, &mut ref_y);
        project(&packed, x, &mut tmp);
        restore(&tmp, &map, &mut got);
        assert_eq!(got, ref_y);
    }
    let mut dense = [0u128; 5];
    let mut reuse = [0u128; 5];
    for k in 0..5 {
        for compact in [k % 2 == 1, k % 2 == 0] {
            if compact {
                reuse[k] = measure(
                    |x| {
                        project(black_box(&packed), x, &mut tmp);
                        restore(&tmp, black_box(&map), &mut got);
                        black_box(&got);
                    },
                    &inputs,
                );
            } else {
                dense[k] = measure(
                    |x| {
                        project(black_box(all), x, &mut ref_y);
                        black_box(&ref_y);
                    },
                    &inputs,
                );
            }
        }
    }
    println!("rust_q8_integer ns_per_projection dense={dense:?} packed_and_expand={reuse:?} pack_once_ns={setup_ns}");
    let mut ratios: [u128; 5] = std::array::from_fn(|i| dense[i] * 1000 / reuse[i]);
    ratios.sort_unstable();
    println!(
        "paired_speed_milli={} min={} max={} inputs={} all_scores_equal=true",
        ratios[2],
        ratios[0],
        ratios[4],
        inputs.len()
    );
}
