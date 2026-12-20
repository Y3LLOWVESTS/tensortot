# TT20 experiment 2 · Attention from paired rotations

Run `bash scripts/tt20.sh micro` from the repository root for three prompts, `bash scripts/tt20.sh screen` for 18 or `bash scripts/tt20.sh full` for all groups. Read `audit.tsv` for decisions on Dense histories and the individual rates files for autonomous generation. Only a full run fits Compact. Earlier screens show it as off in the console. The zero in its audit column on those screens is a placeholder.

## From a stationary lag rule to a query-dependent score

TT19 Compact adds the contributions of the last 16 tokens and allows a phrase continuation override. To test what gets lost, TT20 takes the actual first-layer query and key weights from the unchanged GGUF. It compiles a lookup for the 256 most common pending inputs in the first teacher corpus, six heads, and 16 positive lags. Out-of-table queries produce missing features. Out-of-table keys are skipped. The lookup excludes self because it is used to select earlier words.

For a pair of query components (a,b), key components (c,d), and positive relative angle θ, the rotated score contributes

`(ac + bd) cos θ + (ad − bc) sin θ`.

The adapter uses the checkpoint implementation's existing rotations. These two components have even and odd parity. Each head sums 24 pairs and scales by the square root of 48. The compiler checks the sum against the ordinary relative rotation on 21,504 examples. Maximum absolute discrepancy was about 0.0000019 before quantization. This is an algebra check for the unmodified relative rotation. Native uses the highest earlier affinity per head, discarding softmax magnitudes and value vectors. It captures only one aspect of the first attention layer.

Each mode retains the sparse TT19 vote learner. Six fixed skip features are replaced by the six selected earlier token IDs paired with the current query token. All other feature definitions remain the same. Each bucket keeps its four largest absolute votes for timed decisions. Score codes use signed 16-bit integers at scale 256, clipped at ±32,767. A tie chooses the most recent position. The six head scores occupy eight padded lanes. Each table uses 16 MiB and the trial constructs three tables.

| Mode | Training starts | Retrieval method |
|---|---:|---|
| Prune | 256 | TT19 skip features |
| Native | 256 | Unmodified paired query and key contributions |
| Orbit | 256 | TT16 fixed-point paired field modulates those contributions |
| Shift | 256 | Same rule with the TT16 phase control |
| More | 512 | Same features as Prune |
| Recall | 512 | Same features as Orbit |

For Orbit the two terms E and O at a lag become `E + O + ((L + R) E + (L − R) O) / 512`, with L and R from the historical integer field for that head pair. The gain and head mapping are empirical choices. The phase shift permutes lags 2 through 15 in the zero-based field schedule. The map changes token selection, so a negative control matters. The K8DNZ observer and the fixed geometry stay unchanged. GGUF floating-point arithmetic stays inside the comparison adapter.

## Training and controls

The same four introductory phrases, eight nouns and eight endings as TT19 produce 256 teacher starts. A second disjoint grid adds 256 starts, including naming contexts. The teacher generates greedily up to 64 decisions per start. The two banks observe 725 and 969 distinct winners. The script rejects exact evaluation prompt overlap. Training uses the model on separate prompts and never reads test continuations. The second grid was motivated by the three pilot errors. The independent eight TT20 prompts are therefore the better check on this change.

Compare Native with Prune for retrieval, Orbit with Native and Shift for phase, More with Prune for the corpus change and Recall with More for phase-conditioned retrieval in the expanded corpus. The bank for key lookups stays frozen from the first 256 prompts. The first screen on 96 decisions scored Prune 30, Native 31, Orbit 34 and Shift 32. The expanded teacher raised both More and Recall to 39. No fast predictor reproduced an entire pilot reply.

Names in this batch are local to TT20. In particular Orbit is the query-dependent experiment here, while TT18 Orbit was a 512-row additive field. Compact is retained as the cross-run control.
