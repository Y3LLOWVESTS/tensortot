fn words(v: &[&str], text: &str) -> Vec<usize> {
    let mut p = vec![1];
    for s in text.split_whitespace() {
        let word = format!("▁{s}");
        p.push(
            v.iter()
                .position(|&w| w == word)
                .unwrap_or_else(|| panic!("missing piece {word}")),
        );
    }
    p
}
struct Case {
    label: String,
    p: Vec<usize>,
    limit: usize,
    set: &'static str,
}
const CAL: &[&str] = &[
    "The sun was hot",
    "A man had a small",
    "It was time to go",
    "My friend and I",
    "There was a big red",
    "The cat was very",
    "The dog was little",
    "The man went to the",
    "One day a little",
    "It was a cold",
    "My little cat had",
    "A big dog was",
    "The water was very",
    "One night a man",
    "There was a little",
    "The sun went to",
];
const STRESS: [&str; 7] = [
    "unseen2",
    "novel4",
    "prior-new0",
    "unseen3",
    "prior-extra1",
    "prior-final6",
    "fresh4",
];

fn cases(cache:&Path, v:&[&str])->Vec<Case>{
    let mut all: Vec<Case> = fs::read_to_string(cache.join("prompts.tsv"))
        .unwrap()
        .lines()
        .map(|line| {
            let c: Vec<_> = line.split('\t').collect();
            Case {
                label: c[1].into(),
                p: c[3].split(',').map(|x| x.parse().unwrap()).collect(),
                limit: c[2].parse().unwrap(),
                set: if c[0] == "7" { "dev" } else { "old" },
            }
        })
        .collect();
    assert_eq!(all.len(), 152);
    for (i, s) in [
        "One day a little dog saw my red boat",
        "The girl and a small bird went to the water",
        "My father found a black cat by the river",
        "A little boy sat with his friend under a tree",
        "The old man saw the red ball on the boat",
        "One morning my friend found a white fish",
        "A big dog went to the house with a girl",
        "The little bird saw a green tree by the door",
    ]
    .iter()
    .enumerate()
    {
        let p = words(v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt24-new-{i}"),
            p,
            limit: 64,
            set: "blind",
        });
    }
    for (i, s) in [
        "A white fish saw the little boy",
        "The green tree was by my house",
        "My red boat went to the water",
    ]
    .iter()
    .enumerate()
    {
        let p = words(v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt32-fresh-{i}"),
            p,
            limit: 32,
            set: "tt32-fresh",
        });
    }
    for (i, s) in [
        "My friend saw a white bird by the green tree",
        "The little dog sat by the boat with a boy",
        "A black cat went to the river with my father",
    ]
    .iter()
    .enumerate()
    {
        let p = words(v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt33-new-{i}"),
            p,
            limit: 64,
            set: "tt33",
        });
    }
    for (i, s) in [
        "My little cat saw a green bird by the river",
        "One day the boy found a white boat under a tree",
        "A red fish went to the water with my friend",
    ]
    .iter()
    .enumerate()
    {
        let p = words(v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt34-new-{i}"),
            p,
            limit: 64,
            set: "tt34",
        });
    }

 include!("reserve.rs");
 all
}
