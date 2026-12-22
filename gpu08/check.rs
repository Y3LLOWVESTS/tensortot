use super::{
    field::Path08,
    fs, gguf,
    model::{Cache, Fused, State},
    Case, Head, Packed, Path,
};
fn load(p: &Path08, k: usize, ring: &State) -> State {
    std::array::from_fn(|i| ring[p.slot(k, i)])
}
// Q64 is checked for exact representation on this sample. Model calculations
// round at residual boundaries, never inside the integer geometry module.
fn lift(v: f32) -> i128 {
    const SCALE: f64 = (1u128 << 64) as f64;
    assert!(v.is_finite() && v.abs() < (1u32 << 30) as f32);
    let n = f64::from(v) * SCALE;
    assert_eq!(
        n,
        (n as i128) as f64,
        "Q64 cannot represent this value exactly"
    );
    n as i128
}
fn move_by(p: &Path08, k: usize, ring: &mut State, delta: State, integrate: bool) {
    let prev = *ring;
    if integrate {
        let end = p.integrate(k, prev.map(lift), delta.map(lift));
        *ring = end.map(|v| (v as f32) * (1.0 / (1u128 << 64) as f32));
        for j in 0..288 {
            let direct = prev[p.slot(k, j)] + delta[j];
            assert_eq!(
                ring[p.slot(k + 1, j)].to_bits(),
                direct.to_bits(),
                "tick integration drift"
            );
        }
    } else {
        for j in 0..288 {
            ring[p.slot(k + 1, j)] = prev[p.slot(k, j)] + delta[j];
        }
    }
}
fn step(p: &Path08, net: &Fused, id: usize, kv: &mut Cache, span: usize) -> State {
    let emb = net.embedding08(id);
    let mut ring = [0.; 288];
    for i in 0..288 {
        ring[p.slot(0, i)] = emb[i];
    }
    for start in (0..6).step_by(span) {
        let entry = load(p, start * 2, &ring);
        for l in start..start + span {
            let (a, key, val) = net.attention08(entry, l, kv);
            kv.append08(l, key, val);
            move_by(p, 2 * l, &mut ring, a, span == 1);
            let middle = if span == 1 {
                load(p, 2 * l + 1, &ring)
            } else {
                std::array::from_fn(|j| entry[j] + a[j])
            };
            let b = net.ffn08(middle, l);
            move_by(p, 2 * l + 1, &mut ring, b, span == 1);
        }
    }
    net.finish08(&load(p, 12, &ring))
}
pub fn run(m: &gguf::Model, all: &[Case], out: &Path, p: &Path08) {
    let net = Fused::new(m);
    let mut head = Packed::from_head(&Head::new(m.get("output.weight").unwrap().data(m)));
    let mut lines=String::from("depth_groups\tdecisions\tsame_id\tall_scores_bitwise\tcorrect_KV_layer_positions\ttotal_KV_layer_positions\tcorrect_final_states\tpositions\n");
    for span in [6, 2, 1] {
        let mut totals = [0usize; 6];
        for idx in [0usize, 16, 31] {
            let c = &all[idx];
            let mut gold = Cache::new();
            let mut evaluated = Cache::new();
            let mut id = c.p[0];
            for t in 0..c.p.len() + c.limit.min(16) - 1 {
                let y = net.step(id, &mut gold);
                let z = step(p, &net, id, &mut evaluated, span);
                totals[3] += gold.same08(&evaluated);
                totals[4] += (y.map(f32::to_bits) == z.map(f32::to_bits)) as usize;
                totals[5] += 1;
                if t + 1 < c.p.len() {
                    id = c.p[t + 1];
                    continue;
                }
                let reference = head.pick(&y);
                let scores = head.scores.clone();
                let candidate = head.pick(&z);
                totals[0] += 1;
                totals[1] += (candidate == reference) as usize;
                totals[2] += scores
                    .iter()
                    .zip(&head.scores)
                    .filter(|(a, b)| a.to_bits() == b.to_bits())
                    .count();
                if reference == 2 {
                    break;
                }
                id = reference;
            }
        }
        let [n, correct, score_count, matching, states, positions] = totals;
        let exact = correct == n
            && score_count == n * 15072
            && states == positions
            && matching == 6 * positions;
        let name = match span {
            6 => "Frozen6",
            2 => "Pairs",
            _ => "Trajectory",
        };
        println!("{name:<10} | {correct}/{n} IDs | {states}/{positions} states | {matching}/{} layer-KV pairs | {score_count}/{} scores | {}",6*positions,n*15072,if exact {"EXACT sample"} else {"REJECT"});
        lines += &format!(
            "{}\t{n}\t{correct}\t{score_count}\t{matching}\t{}\t{states}\t{positions}\n",
            6 / span,
            6 * positions
        );
        if span == 1 {
            assert!(exact && n > 0, "Trajectory differs from Dense");
            println!(
                "Integer climb | {} ticks | {} exact residual coordinates",
                128 * positions,
                12 * 288 * positions
            );
        }
    }
    fs::write(
        out.join("geometry.tsv"),
        (0..=12).fold(
            String::from("boundary\tclimb\ttick\tturn_a\tturn_c\tslot_a\tslot_c\n"),
            |s, i| {
                s + &format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    i,
                    p.j[i],
                    128 + p.j[i],
                    p.turn[i],
                    p.turn[i].wrapping_add(crate::vision::H),
                    p.shift[i],
                    p.slot(i, 144)
                )
            },
        ),
    )
    .unwrap();
    fs::write(out.join("audit.tsv"), lines).unwrap();
}
