# TensorTot TT12 · What would it take to keep Fold's speed?

**The 53× and 76× targets remain open.** The fastest path to match all 90 complete Dense replies was Combined at 3,324.73 tokens/s, 4.2286× Dense and 1.9372× TeamDense. It retained the six-layer state. Fold generated 63,200.10 candidates/s but matched zero complete replies. The untimed repair experiment isolated an error in the cached history and checked a local repair on 106 starts.

This release extends TensorTot commit `c896630cf474373629e2bea6bc7ad60826d4389d`. All previous experiments and the fixed-point vision core are unchanged. The model under test is TinyStories 15M Q4_0, greedy decoding, batch size one, four CPU workers. The reference is TensorTot Dense. These results do not establish compatibility with llama.cpp or Ollama.

## Read the experiments

| Directory | Test |
|---|---|
| [field](field/README.md) | Compare a learned correction, opposite integer-field samples and a channel permutation. |
| [body](body/README.md) | Preserve all six layers, share packed Q4 loads and test what is lost at each earlier exit. |
| [head](head/README.md) | Eliminate output rows with four- or seven-bit upper bounds and rescore contenders. |
| [repair](repair/README.md) | Exchange cache histories, protect future keys and values and retry only the last feed-forward module. |

## Results

Throughput is pooled across two warm passes with reversed rotation. The last column counts distinct, fully matching starts across all four groups. Candidate throughput can be high on an entirely different generated sequence. Only paths matching Dense throughout qualify for the speed comparison.

| Path | Warm tokens or candidates/s | × Dense | Whole replies |
|---|---:|---:|---:|
| Dense | 786.25 | 1.00 | 90/90 |
| TeamDense | 1,716.24 | 2.18 | 90/90 |
| TeamFine | 2,987.69 | 3.80 | 90/90 |
| Tandem | 2,964.63 | 3.77 | 90/90 |
| Mixed | 3,101.17 | 3.94 | 89/90 |
| Band4 | 1,795.65 | 2.28 | 90/90 |
| Band7 | 1,738.96 | 2.21 | 90/90 |
| **Combined** | **3,324.73** | **4.23** | **90/90** |
| Blend | 3,517.92 | 4.47 | 89/90 |
| Rapid | 46,866.03 | 59.61 | 0/90 |
| Rank | 45,318.25 | 57.64 | 0/90 |
| Fold | 63,200.10 | 80.38 | 0/90 |
| Context | 62,753.43 | 79.81 | 0/90 |
| Orbit | 49,067.80 | 62.41 | 0/90 |
| Shuffle | 49,249.04 | 62.64 | 0/90 |
| Wide | 13,672.49 | 17.39 | 0/90 |
| Exit3 | 4,978.79 | 6.33 | 0/90 |
| Exit5 | 3,227.60 | 4.11 | 0/90 |

The slower warm pass of Combined was 4.1058× Dense. Its pooled throughput exceeded TeamFine by 11.3% on this launch. That difference can vary with scheduling and temperature. It is a single-machine observation.

| Group | Distinct prompts | Dense outputs once | Dense tokens/s | Combined tokens/s |
|---|---:|---:|---:|---:|
| Warm, previously benchmarked | 18 | 768 | 786.25 | 3,324.73 |
| Extended, warm | 48 | 3,968 | 773.23 | 3,344.67 |
| Prior cold | 16 | 1,024 | 786.34 | 3,402.15 |
| New cold | 8 | 512 | 780.36 | 3,437.11 |

## Where the high-speed draft loses the answer

1. Fold can select only 256 IDs. On 768 warm positions with the correct history supplied, the Dense winner was outside that set 125 times. Of the 643 available winners it chose 286. That leaves 357 ranking errors even where the correct ID was available.
2. In a separate controlled test the same learned early state received either the restricted head or the full head. Correct choices rose from 288 to 290. Opening the vocabulary recovered five positions and lost three. On the new prompts it went from 180 to 182. This isolates the effect of opening the list on that estimate.
3. The orbit trace added 17 net correct decisions to Fold on the warm prompts. The shuffled version tied it and beat it by seven on the newer prompts. The geometry did not explain the gain.
4. A trained exit after five full layers still missed 423 of 1,280 fixed-history choices. TeamFine with all six layers got all 1,280. The tested early projections have not recovered the missing computation.
5. A high rate on an unchecked path cannot be paired with another path's accuracy. Even at 63,200 candidates/s, a proposal already takes roughly 15.82 microseconds. The 46,387.8 tokens/s historical floor allows 21.56 microseconds total. A serial draft leaves 5.74 microseconds per position. At 482 warm misses out of 768, even free error detection would leave about 9.1 microseconds per wrong choice for repair. Combined averaged 301 microseconds per complete step. This illustration assumes additive average costs and ignores the extra work required to reconstruct deeper history.
6. Savings at the output still help. Band4 needed original Q8 scores for about 1.8% of all rows in the two audits. The rest still cost suffix tests or midpoint computations. The instrumented warm Tandem body alone averaged 272.2 microseconds. Deleting the output projection entirely would leave that body well above the target budget in this measurement. Component timings interleave audit work and are independent of the live throughput measurements.

### One exact failure and a limited repair

Blend's only mismatch was the 64th decision of novel4, where 1033 replaced 9115. Recomputing that step with three digits on the existing Mixed history still gave 1033. Running the lower-precision step with the preserved history restored 9115. This is direct evidence that cached state was sufficient to cause the failure.

The follow-up held every persistent key and value equal to Paired, then used reduced precision only after the last cache write. That fixed novel4 but failed at two other close decisions. Retrying the final module on score gaps of 0.1 or less recovered both. The Guard diagnostic matched 7,808 decisions over 106 starts with 439 retries. Only eight starts were added after choosing the threshold. Paired also matched all 7,808. These are fixed-history checks without a timed Guard result or a general proof.

The next useful research criterion is a cheaper way to preserve or reconstruct the missing state before it affects the next step. For this model, a new method should be tested on full independent generation and previously unseen starts. A change to the output list or confidence threshold alone has no evidence of closing the measured gap.

## Reproduce the evidence

Run from the repository root. With no model or compiler, check file digests and recalculate reply matches, first differences, stops, rates and ratios from the retained IDs and timing rows.

```bash
bash scripts/tt12-verify.sh
bash scripts/tt12.sh review
```

Live runs need an Intel Mac with AVX2, Bash, shasum, gzip, awk, rustc and the macOS command line tools. The saved launch used x86_64 macOS 15.7.7, Rust 1.96.1 and LLVM 22.1.2. It used native CPU optimization, opt-level 3 and overflow checks. There is no server or external Rust package dependency.

Reuse the original checkpoint under `models/stories15M-q4_0.gguf` or `$HOME/Downloads/stories15M-q4_0.gguf`, or set `TINY_GGUF` to the absolute path. The repository excludes weights. The TT11 record identifies this pinned source for researchers who need the model.

```bash
mkdir -p models
test ! -e models/stories15M-q4_0.gguf && curl --fail --location --output models/stories15M-q4_0.gguf 'https://huggingface.co/ggml-org/models-moved/resolve/aa8fd9b9b46c50f05dd4eac3ba4ea456e5cdafaa/tinyllamas/stories15M-q4_0.gguf'
printf '%s  %s\n' '6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04' 'models/stories15M-q4_0.gguf' | shasum -a 256 -c -
```

Run the benchmark, the separate cache diagnostic and the comparison with the saved artifacts.

```bash
bash scripts/tt12.sh full && bash scripts/tt12-repair.sh && bash scripts/tt12-verify.sh latest repair
```

Use `bash scripts/tt12.sh check` to compile the main executable and verify the model. The shorter `bash scripts/tt12.sh screen` performs one warm pass, eight new cold starts and the audits. A screen run cannot satisfy the full gate.

For independent prompts put a cap, one tab and comma-separated input IDs on each line. Omit a header. Supply distinct nonempty prompts using IDs below 32,000. The cap must be positive and input length minus one plus cap must fit 128 positions. Use full mode for these cases. The following example creates a private input file and adds one cold case.

```bash
custom="$(mktemp)"
printf '24\t1,9038,2501,263,931\n' > "$custom"
bash scripts/tt12.sh full "$custom"
d="$(cat runs/tt12/latest)"
awk -F '\t' '$1 ~ /^custom/' "$d/cold.tsv"
```

Private inputs and generated IDs remain in runs. The strict latest comparison is for the default suite. For a custom run inspect its own files and verify them with `(cd "$d" && shasum -a 256 -qc results.sha256)`.

## Protocol and limitations

The fixed-frustum check runs first. Integer turns, half-turn separation and deterministic samples stay in the original vision core. Matrix arithmetic, normalized state estimates, logits and wall-clock timings belong to the separate inference adapter. The orbit feature is a proposed transfer of the geometry to embeddings.

The 16 TT10 calibration starts provide 1,024 decisions. Another 64 provide 4,096 decisions with 443 distinct winners. Exact equality of calibration and evaluation prompts is rejected. Related phrases can occur across groups. Fit took 10.79 seconds after opening the model. Interval table construction, training, prefix preparation for warm trials, audit passes and evidence writing are outside generation timing.

Warm prompts share only an immutable Dense prefix through the penultimate input token. Each mode starts with a private fork. Cold timings include cache creation and prompt processing. Each timed decoder feeds back its own choices and stops at EOS ID 2 or its cap. EOS is retained for comparisons and excluded from throughput. All reference cases reached their caps, so natural EOS behavior is untested here. The second warm pass requires identical IDs. For each prompt the mode order rotates and reverses on the second pass. Results count distinct prompts once.

The TT10 gate requires the same mode to match every complete reply, reach at least 53.342× paired Dense on each warm pass and deliver at least 46,387.8 tokens/s pooled. The stretch gate uses 75.9837× and 62,566.37 tokens/s. A successful process exit means the experiment completed. The summary gives the scientific verdict independently.

## Files

- `native/tt12/main.rs` contains the fixtures and setup. `bench.rs` controls timing and comparisons. `base.sha256` pins inherited code and fixtures.
- `evidence/tt12` retains timing rows, aggregate rates, fixed-history audits, depth results, run configuration, compressed ID traces, summaries and digests for the default runs.
- `runs/tt12/latest` and `runs/tt12/latest-repair` point to the most recent successful local runs. Build products and private runs remain untracked.
- Each `*.ids.gz` preserves inputs and generated answers for inspection. The repair trace stores its Dense reference and the comparison tables record each path's agreement. The verifier checks that its first 90 references match the timed suite.
- Timing varies across machines. An ID or audit mismatch against the archived run warrants examining that case and the compiler configuration before comparing speeds.
