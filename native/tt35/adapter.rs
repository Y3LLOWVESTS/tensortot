// The comparative floating-point path stays here and in the prior kernels.
fn inputs35(x: &State) -> Input35 {
    std::array::from_fn(|b| quant::<3>(&x[b * 32..][..32]))
}
// First layer only. A full prompt's K and V depend only on the input tokens,
// layer-zero normalization, and positions. No continuation labels are needed.
fn capture35(net: &Fused, ids: &[usize], kv: &mut Cache) -> State {
    assert!(!ids.is_empty() && ids.len() <= MAX);
    let layer = &net.0.layers[0];
    kv.pos = 0;
    let mut x = [0.; D];
    for (t, &id) in ids.iter().enumerate() {
        assert!(id < VOC);
        expand(&net.0.embedding[id * 162..][..162], &mut x);
        let a = tandem::<3, { 3 * D }>(&layer.q, &norm(&x, &layer.an));
        let mut q: State = a[..D].try_into().unwrap();
        let mut k: State = a[D..2 * D].try_into().unwrap();
        rotary(&mut q, &mut k, &net.0.rot[t]);
        kv.key[t] = k;
        kv.value[t].copy_from_slice(&a[2 * D..]);
        kv.pos = t + 1;
        if t + 1 == ids.len() {
            let mut tmp = [0.; D];
            for (h, dst) in tmp.chunks_exact_mut(H).enumerate() {
                lanes::<0>(&q, kv, 0, t, h, dst);
            }
            let att = tandem::<3, D>(&layer.o, &tmp);
            for i in 0..D {
                x[i] += att[i];
            }
        }
    }
    norm(&x, &layer.fnorm)
}
// Additional evaluation prompts are frozen from the supplied TT34 source.
const EXTRA35: [&str; 17] = [
    "One day a little dog saw my red boat",
    "The girl and a small bird went to the water",
    "My father found a black cat by the river",
    "A little boy sat with his friend under a tree",
    "The old man saw the red ball on the boat",
    "One morning my friend found a white fish",
    "A big dog went to the house with a girl",
    "The little bird saw a green tree by the door",
    "A white fish saw the little boy",
    "The green tree was by my house",
    "My red boat went to the water",
    "My friend saw a white bird by the green tree",
    "The little dog sat by the boat with a boy",
    "A black cat went to the river with my father",
    "My little cat saw a green bird by the river",
    "One day the boy found a white boat under a tree",
    "A red fish went to the water with my friend",
];
fn prompts35(cache: &Path, words: &[&str]) -> Vec<(usize, Vec<usize>)> {
    use std::io::BufRead;
    let parse = |p: &str| {
        p.split(',')
            .map(|i| i.parse::<usize>().unwrap())
            .collect::<Vec<_>>()
    };
    let mut hold = fs::read_to_string(cache.join("prompts.tsv"))
        .unwrap()
        .lines()
        .map(|s| parse(s.split('\t').nth(3).unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(hold.len(), 152);
    for text in EXTRA35 {
        let mut ids = vec![1];
        for word in text.split_whitespace() {
            let piece = format!("▁{word}");
            ids.push(words.iter().position(|&w| w == piece).unwrap());
        }
        hold.push(ids);
    }
    let f = std::io::BufReader::new(fs::File::open(cache.join("teacher.tsv")).unwrap());
    let mut out: Vec<(usize, Vec<usize>)> = vec![];
    for (i, line) in f.lines().enumerate() {
        let line = line.unwrap();
        let p = parse(line.split_once('\t').unwrap().0);
        if hold.iter().any(|h| p.starts_with(h)) || out.iter().any(|(_, v)| v == &p) {
            continue;
        }
        assert!(p.len() <= MAX && !p.is_empty() && p.iter().all(|&v| v < VOC));
        out.push((i + 1, p));
        if out.len() == N35 {
            break;
        }
    }
    assert_eq!(out.len(), N35, "need 32 distinct training prompts");
    out
}
#[inline(never)]
fn three35(w: &Matrix, x: &State) -> [f32; F] {
    paired_gate::<3>(w, x)
}
#[inline(never)]
fn projected35<const B: usize, const GRAY: bool>(v: View35, x: &State) -> [f32; F] {
    let d = inputs35(x);
    let t = build35::<B, GRAY>(&d);
    apply35(v, &t)
}
fn run_arm35(id: usize, w: &Matrix, v: View35, x: &State, builders: &[Builder35; 2]) -> [f32; F] {
    match id {
        0 => three35(w, x),
        1 => match builders[0] {
            Builder35::Parallel => projected35::<32, false>(v, x),
            Builder35::Gray => projected35::<32, true>(v, x),
        },
        2 => match builders[1] {
            Builder35::Parallel => projected35::<16, false>(v, x),
            Builder35::Gray => projected35::<16, true>(v, x),
        },
        _ => unreachable!(),
    }
}

// macOS x86_64 resource.h has two 16-byte timevals and 14 longs.
// Report the peak of the whole comparison process, including setup.
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
fn peak35() -> String {
    #[repr(C)]
    struct Usage {
        times: [i64; 4],
        counters: [i64; 14],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, r: *mut Usage) -> i32;
    }
    let mut r = Usage {
        times: [0; 4],
        counters: [0; 14],
    };
    if unsafe { getrusage(0, &mut r) } == 0 && r.counters[0] > 0 {
        r.counters[0].to_string()
    } else {
        "unavailable".to_owned()
    }
}
#[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
fn peak35() -> String {
    "unavailable".to_owned()
}
