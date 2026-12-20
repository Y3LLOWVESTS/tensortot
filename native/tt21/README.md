# TT21 · Can an inexpensive state carry context?

TT21 measures what an early word can change after it has fallen out of an eight-token window. It then asks whether a recurrent draft can preserve that information in independent generation. [TT21B](../tt21b/README.md) separately restores the six-layer body to isolate candidate omissions.

## Reproduce

Follow [the root requirements](../../README.md) for Intel macOS, Rust with AVX2 and FMA, the command line tools and the pinned TinyStories 15M Q4_0 model. Set `TINY_GGUF` to its absolute path if the model is outside the standard locations. These commands run from the repository root.

```bash
bash scripts/tt21-verify.sh
bash scripts/tt21-report.sh
bash scripts/tt21b-report.sh
```

The saved reports only read the archived results. To run the small experiments from scratch use the following sequence.

```bash
bash scripts/tt21.sh small
bash scripts/tt21.sh confirm
bash scripts/tt21b.sh
bash scripts/tt21-verify.sh latest
```

The first run builds the teacher cache if needed. To regenerate just that cache run `bash scripts/tt21-prepare.sh`. The cache holds 512 training trajectories, 32,705 teacher decisions and 16 scores per decision. It also holds evaluation input IDs. It contains no evaluation continuations. The independent run directories contain generated output files. Both live under ignored `runs/`. A clean preparation reproduced the pinned teacher and input digests. Training takes place before each group of screens. Cached data amortizes the cost of the teacher. TT21 and TT21B perform native inference with the same GGUF and use the same token IDs, caps and greedy EOS condition per case. The execution adapter uses four workers where supported. The field geometry remains in [the integer observer](../../src/vision.rs).

Use individual modes `probe`, `pairs`, `dev`, `transfer` or `test` in place of `small` for a narrower run. Example commands follow.

```bash
bash scripts/tt21.sh probe
bash scripts/tt21-report.sh probe
cat "$(cat runs/tt21/probe)/probe/coverage.tsv"
```

The latest verifier checks the two grouped launches and TT21B. Small and confirm have separate pointers. A single-mode run only updates its own pointer. Use the standard group names in the report command.

## Protocol

| Screen | Inputs | Cap | Purpose |
|---|---:|---:|---|
| probe | 3 | 32 | Original story, forest and boy cases |
| pairs | 8 pairs | 1 | Change one noun with at least eight identical trailing tokens |
| dev | 8 | 32 | First 32 steps of TT20B's second group |
| transfer | 8 new pairs | 1 | Change the introductory phrase and the shared tails |
| test | 8 new | 48 | Independent autoregressive check after freezing the variants |

The first three screens informed the implementation. The last two were first scored after commit `d1f2e51`. Prompt texts are constructed TinyStories phrases. These are small development measurements. A one-token probe measures a decision. The multi-token screens together measure 19 distinct starts and 736 decisions. No full TT20D benchmark was performed.

Each test history starts with the prompt. The [teacher](teacher.rs) and TT20D calibration stop before a training history can begin with an evaluation prompt. The [cache reader](cached.rs) checks the same exclusion for every teacher step. Soft teacher targets use logit differences from the winner rounded to 1/256. The held-out prompts serve only to enforce exclusion before evaluation. The seed, tables and rules are frozen during decoding. No script trains on stored test answers.

Each path processes the whole prompt from IDs, advances from its own decisions and stops at EOS or the cap. The timer charges prompt processing, context updates, scoring and token selection. Candidate decoding uses neither Dense state nor Dense answers. After timing, a separate audit replays Dense decisions to measure conditional agreement. Each audited first disagreement must equal the first difference from the corresponding autonomous output. Reference answers are generated afresh. They are never inputs to a timed draft.

Dense, TeamDense and Simd each run once per case. Each inexpensive draft runs 128 times on the same case with a new history on every pass. The runner checks identical IDs across repetitions. The `tok/s` and `us/tok` columns in the TT21 report include the repetitions and their equality checks. The `first_us` column measures the first trial per prompt, including prompt work. The first trial is sensitive to cache warmth, run order and scheduling. Repeated hot timings are especially optimistic for the small lookup tables. Use the first trials to compare against the once-per-prompt controls. Time excludes compilation, teacher generation, fitting and offline audits. EOS decisions cost time and count for agreement. Throughput counts emitted non-EOS tokens.

## Experiments

### 1. Incremental suffix memory

Run `bash scripts/tt21.sh probe`. [context.rs](context.rs) builds 117,318 nodes over suffixes of length 0 through 8. Each node has back links to shorter suffixes. One transition consumes one token. Missing edges fall back to the longest available suffix. Each teacher candidate with integer deficit g adds integer mass `floor(8388608 / (256 + g)²)`. Lower-order scores supply smoothing. Each node retains at most 16 candidate IDs. Last, Pair, Four and Eight read the same state with different maximum suffix lengths. On 96 decisions they scored 30, 37, 39 and 39. Recall scored 38. The long window did not fix the first disagreement on any of the three starts.

### 2. Paired state and learned retention

Use `bash scripts/tt21.sh small` to compare Decay, Spin, Gate, Dual and Mix. [field21.rs](field21.rs) keeps 64 learned values arranged in 32 pairs. Integer phase steps are derived from the stationary K8DNZ field. Opposite samples and a quarter-turn offset provide the two components of a rotation. Normalization, learned model weights and training gradients belong to the floating-point inference adapter. The choice of rates and how to apply them to the transformer proxy are experimental.

For input t and previous state h, compute r = R h. The next state is a learned write vector plus a retained fraction of r. The readout is the elementwise product of r and a token-specific read vector. A candidate gets its log prior plus a dot product with that readout. Decay has fixed decay factors with zero phase. Spin rotates with the same decay factors. Gate learns per-token and per-coordinate retention capped at 0.997. Dual averages Gate and Decay adjustments. Mix adds a four-token correction to Spin. Six training epochs use teacher weights proportional to exp(−g / 320) restricted to the available candidates. Each trajectory starts from cleared state. Only its own earlier tokens contribute.

The offline reset in `coverage.tsv` reconstructs Gate from the last eight IDs alone while keeping the same current token and candidate rule. On the eight new prompts, older context repaired 31 decisions and broke 17. It lifted agreement from 175/384 to 189/384. On the same prompts, fixed decay got 178/384 and rotation alone got 179/384. The small sample does not identify a stable advantage for rotation alone.

### 3. Subject memory

Run `bash scripts/tt21.sh pairs` or `bash scripts/tt21.sh transfer`. [topics.rs](topics.rs) retains the first of eight noun IDs from the teacher grid within the first eight input positions. It keys a conditional distribution by that ID, the current token and whether this token occurred earlier. Topic chooses the most likely candidate. Link adds Gate's residual. Broad uses the global 64-candidate distribution for the current token. These are deliberately simple controls for the relationship between an earlier entity and later word choice.

Select and Route consult a separate set of 22 rules. Of 512 teacher streams, 384 fit subject-conditioned and ordinary rankings and 128 check them. A rule needs at least eight fitting examples for each ranking, four validation examples, at least half correct and a gain of two validation decisions. Select otherwise uses Recall. Route otherwise uses Fuse. Fuse adds the signed TT20D Recall votes divided by 1,400 to Gate's scores over the available 16 candidates. This scale is an experimental choice.

On the first paired screen, Dense changed its decision for all eight noun swaps. Eight got both sides of 0/8 pairs right, Recall 3/8, Gate 4/8 and Route 7/8. On transfer, Dense changed its answer in five pairs. Route matched both sides on those five and got one of two right on just one of the three where Dense stayed constant. It learned to respond to the earlier noun more reliably than it learned when to ignore it. Transfer totals were Recall 7/16, Gate 11/16 and Route 11/16. Topic alone scored 15/16 on development pairs but only 93/256 on longer development histories.

## Multi-token results

| Method | Probe hits / 96 | Dev hits / 256 | New hits / 384 | Complete new replies / 8 |
|---|---:|---:|---:|---:|
| Recall | 38 | 123 | 187 | 0 |
| Wide | 38 | 131 | 189 | 0 |
| Eight | 39 | 126 | 177 | 0 |
| Decay | 42 | 134 | 178 | 0 |
| Spin | 44 | 131 | 179 | 0 |
| Gate | 44 | 132 | 189 | 0 |
| Dual | 43 | 137 | 191 | 0 |
| Fuse | 42 | 138 | 192 | 0 |
| Route | 42 | 138 | 193 | 0 |

On the new prompts, Route repaired 23 Recall mistakes and lost 17 correct choices. Its independent prefixes totaled nine matching tokens across the eight starts, with the first mismatch always at decision seven or earlier. First-pass draft throughput was approximately 543,396 tokens/s, versus 599,156 over repeated hot trials. Dense, TeamDense and Simd scored 8/8 at 743, 1,754 and 3,526 tokens/s. Draft speeds measure their own divergent continuations.

The fixed list available to Gate included 305 of 384 target IDs. Every prompt encountered an absent ID by decision ten. Expanding to the 64-entry global list covered 354 but the Broad model scored 188. This changed both the list and the prior. See [TT21B](../tt21b/README.md) for a separate ranking control. Route may override its 16 candidates with a validated subject rule.

## Evidence

[Small](../../evidence/tt21/small/) and [confirmation](../../evidence/tt21/confirm/) include case-level trial tables, coverage interventions, source hashes, timing and output digests. Earlier iterations are preserved under `initial`, `paired` and `gate` in [the evidence tree](../../evidence/tt21/). Use Git revisions `d7141b5`, `8d40ca8` and `cddb96b` for those respective earlier runners. Checksums protect the recorded artifacts. The latest verifier also reconstructs equality and first divergence from locally generated IDs.
