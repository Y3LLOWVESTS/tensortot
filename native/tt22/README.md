# TT22 · Where can a changing field replace work in six layers?

**Fine matched 39/39 complete replies at 3,545.2 tokens/s on a mixed short screen.** The measured gain over Simd was 5.6%. Two changes account for the new arithmetic in Fine. It rotates query and key pairs together and evaluates eight attention exponentials at once. It keeps three activation digits for matrix products. It runs every layer. The learned field replacements failed.

## Read the evidence

From the root, use the first command for a concise summary. The second prints all individual tables, including the failed paths.

```bash
bash scripts/tt22-report.sh pooled
bash scripts/tt22-report.sh
```

| Decoder | Tokens/s | × Dense | × TeamDense | Replies | Body µs/token | Head µs/token |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 708.7 | 1.00 | 0.46 | 39/39 | 1210.41 | 197.00 |
| TeamDense | 1526.0 | 2.15 | 1.00 | 39/39 | 570.33 | 80.56 |
| Simd | 3357.3 | 4.74 | 2.20 | 39/39 | 245.89 | 48.23 |
| Fine | 3545.2 | 5.00 | 2.32 | 39/39 | 229.08 | 49.13 |
| Spin | 4100.4 | 5.79 | 2.69 | 35/39 | 192.75 | 47.42 |

These five methods share the same 39 prompts in curve, confirm, fresh, stress and blind. Each produced 2,032 non-EOS tokens per pass. Each prompt counts once. Two mirrored timing passes per prompt contribute to pooled throughput. Eight prompts were used in development, eight came from TT21, seven were selected for known numerical difficulty and sixteen were newly constructed for TT22. Fine ran faster than Simd in 64 of 78 paired timings. Hardware noise, run order and the evolving build affect small differences. There is no universal equality guarantee. This is a short screening study. The full benchmark was deferred.

The independent profile averaged 2,341 input steps per path including prompt processing. Across these steps Fine took 31.69 µs for QKV, 23.76 for rotary position encoding, cache updates and attention combined, 16.90 for the output projection and residual, 58.86 for normalization and gate/up, 6.16 for activation and 42.09 for down and residual. The attention group fell from 38.06 to 23.76 µs. The three feed-forward stages still cost 107.11 µs/step. These instrumented times exclude final normalization and dispatch overhead outside the six bins. Compare them per input step. The table above instead uses elapsed time per generated token including the prompt.

The observed Dense rate sets budgets of 141.1 µs at 10× and 2.35 µs at 600×. Fine used about 282.1 µs per generated token. Its head alone took 49.13 µs/token. Even making all feed-forward products free would leave too much work for 600×. Optimizing only the smooth part of a calculation has a limited payoff when most time goes into irregular matrix products. These are budgets for this workload and hardware.

## Reproduce

Follow [the root requirements](../../README.md) for an Intel Mac with AVX2 and FMA, Rust (measured with 1.96.1), Bash, Git, Apple command line tools and the exact TinyStories 15M Q4_0 file. Set `TINY_GGUF` to its absolute path or put `stories15M-q4_0.gguf` in `models/` or `$HOME/Downloads/`. The script checks SHA-256 `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04`. Ollama and a separate K8DNZ checkout are unnecessary.

Run only the question of interest. These commands verify the saved inputs, run the historical stress test, then check its generated sequences and agreement flags against the archive.

```bash
bash scripts/tt22-verify.sh
bash scripts/tt22.sh stress
bash scripts/tt22-verify.sh latest stress
```

To regenerate all nine small screens use the following from the repository root.

```bash
set -e
for mode in probe check refine curve confirm fresh stress isolate blind; do
    bash scripts/tt22.sh "$mode"
done
bash scripts/tt22-verify.sh latest
```

| Mode | Starts × cap | Question | Source at measurement |
|---|---|---|---|
| [probe](reuse/README.md) | 3 × 32 | Does the same token imply the same contribution? | cbe5c8e |
| [check](maps/README.md) | 8 × 32 | How much can a 48-channel field and different digit counts recover? | cbe5c8e |
| [refine](flow/README.md) | same 8 × 32 | Do time differences and opposite phases help? Can workers fuse paired channels? | e4f43fd |
| [curve](curve/README.md) | same 8 × 32 | Can smooth functions use a local gradient? | cd46fe2 |
| [confirm](curve/README.md) | 8 × 48 | Do the frozen curves transfer to the TT21 test cases? | cd46fe2 |
| [fresh](curve/README.md) | 8 × 48 | What happens on new starts? | cd46fe2 |
| [stress](precision/README.md) | 6 × 64 and 1 × 112 | Which paths survive earlier precision failures? | 5b9651d |
| [isolate](precision/README.md) | same 7 | Which matrix needs additional precision? | d76c2c0 |
| [blind](precision/README.md) | 8 × 64 | Does the split generalize to another new set? | d76c2c0 |

The [weight audit](curvature/README.md) accompanies refine and all newer launches. No launch requires the full historical sweep. The first run builds the pinned [TT21 teacher](../tt21/README.md) if missing. It has 512 trajectories. The runner checks both its data and the inherited source hashes. It fits on every 16th trajectory for at most 20 decisions each, yielding 621 examples per layer. Targets are Simd feed-forward contributions on teacher histories. Calibration and fitting precede timed generation. Every fitted prefix is checked against evaluation starts. New prompts use the same whole-piece tokenizer as the calibration adapter and are checked for duplicates. No evaluation continuations enter training.

## What was measured

Each method gets a new cache, the same input IDs, the same checkpoint, greedy selection and the same per-case cap and EOS ID 2. No draft receives a reference state or winner. The timer includes cache setup, prompt ingestion, every model calculation, memory lookup, any recomputation, token selection and cache destruction. A cached first projection for frequent tokens is shared by the Simd variants. Cache misses compute directly. Model loading, table preparation, fit, tokenization, diagnostics and writing files are outside generation timing. The original Dense path uses its normal output lookup. TeamDense uses its parallel reference and bounded head. The Simd variants share TT12's four-bit interval head, which refines contenders for the supplied state. Its bounds do not correct an inaccurate state.

For each pass `trials.tsv` records the case, decoder, repetition, non-EOS outputs, elapsed nanoseconds, body and head nanoseconds, exact reply equality including stopping, one-based first mismatch (zero for a match), history skips and total input steps. Only Replay and Slope count skips. Throughput is summed outputs divided by summed seconds. Pass order rotates with prompt and reverses on repetition. Rust requires identical generated IDs between the two passes. Each method's complete reply is compared with a freshly generated Dense reply after all timed decodes.

Separate diagnostic passes produce `profile.tsv` on Dense histories, `error.tsv` for reconstruction on those histories and, from curve onward, `components.tsv` on each candidate's own generated history. The second diagnostic never affects the first timed pass. Output files live in ignored `runs/tt22/` directories. Read their paths from `runs/tt22/<mode>`. The [archive](../../evidence/tt22/) stores per-case timings, diagnostics, build and result hashes, and a checksum of the complete input/output ID file. No model or prompt history is committed. The saved verifier checks checksums and table invariants. Latest verification also compares regenerated ID hashes, counts, matches and first differences. Timing values are expected to vary.

The newest runner exposes all screens. Earlier measurements retain their actual source hashes in `build.txt`. To reproduce one build exactly, create a separate Git worktree at the listed commit and invoke the corresponding runner there. For example, `git worktree add --detach ../tt22-curve cd46fe2` creates the original curve build. Set `TINY_GGUF` before running from that worktree. The consolidated verifier and pooled summary live on the final research branch.
