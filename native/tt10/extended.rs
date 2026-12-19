use super::*;
const LONG: [&str; 8] = [
    "A man and a woman",
    "On a hot day the little dog",
    "I had a little red ball",
    "The boy was very happy",
    "One day a girl and a boy",
    "A small cat went to the house",
    "In the morning the sun was",
    "The little girl had a friend",
];
const EXTRA: [&str; 8] = [
    "It was cold in the house",
    "My friend had a big dog",
    "The boy went to the water",
    "One night a little girl",
    "A happy cat and a small dog",
    "There was a red ball",
    "The sun was hot and the water",
    "A man went to the house with a little",
];
const FINAL: [&str; 8] = [
    "A little boy had a dog",
    "The big red ball was in the water",
    "One day the cat and the girl",
    "The sun went down and it was",
    "A small girl had a friend",
    "On a cold night the little boy",
    "I went to the house and",
    "My little dog was happy",
];
fn suite(v: &[&str]) -> Vec<Case> {
    let mut cases: Vec<_> = prompts(v)
        .into_iter()
        .map(|(label, p)| Case {
            label: label.into(),
            p,
            set: "short",
            limit: 32,
        })
        .collect();
    for (set, starts) in [
        ("long", LONG),
        ("extra", EXTRA),
        ("final", FINAL),
        (
            "fresh",
            [
                "A boy and his little dog",
                "The girl went to the river",
                "One cold morning the man",
                "The big cat had a little",
                "My dog and I went to the",
                "In a small house there was",
                "A red ball went into the water",
                "The little girl and her friend went",
            ],
        ),
    ] {
        for (i, s) in starts.into_iter().enumerate() {
            cases.push(Case {
                label: format!("{set}{i}"),
                p: words(v, s),
                set,
                limit: if set == "fresh" { 96 } else { 64 },
            });
        }
    }
    cases
}
pub(super) fn more(v: &[&str]) -> Vec<Case> {
    let mut cases = suite(&v);
    assert_eq!(cases.len(), 44);
    for (i, s) in [
        "The little dog and the cat went to",
        "My friend and I had a big red ball",
        "One day the sun went down and",
        "A little girl was very happy with her",
        "The man and the boy went to the river",
        "It was a cold morning and my dog",
        "In the house there was a big",
        "One night the little boy went to the water",
    ]
    .into_iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(!cases.iter().any(|c| c.p == p));
        cases.push(Case {
            label: format!("new{i}"),
            set: "new",
            p,
            limit: 112,
        });
    }
    assert_eq!(cases.len(), 52);
    for (i, s) in [
        "A little fish went under the boat",
        "The old man sat by the river",
        "The blue bird was in the tree",
        "One night the wind was cold",
        "A dog found a little red ball",
        "The black cat sat at the door",
        "My father and I went to the beach",
        "The little boy saw a white bird",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(!cases.iter().any(|c| c.p == p));
        cases.push(Case {
            p,
            label: format!("hold{i}"),
            set: "hold",
            limit: 96,
        });
    }
    cases.split_off(12)
}
