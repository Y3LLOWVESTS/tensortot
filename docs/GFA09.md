# GFA09 — Native Shared8 generation qualification

GFA08's code-only replay showed 87.50% fewer logical visits, 1.125x operator acceleration, and no useful temporal reuse. GFA09 moves the surviving shared-weight idea into actual CPU inference. It does not transform the checkpoint, replace the sampler, or claim physical I/O reduction.

## Run

From the TensorTot repository after successful GFA08:

```bash
bash scripts/gfa09.sh
```

The script uses the existing pinned Ollama/llama.cpp build f15458bf676886a48e2d8792f8cf6735fae19794. It compiles only two CPU translation units and a small benchmark into build/gfa09, relinking the other existing objects into an isolated dylib. GFA08's sources, build files, installed Ollama and GGUF are unchanged; no downloads are required. The check mode compiles without loading the model. The current benchmark checks checkpoint size (perform the separate explicit model SHA-256 verification before benchmarking), mmaps it once, disables repacking and uses the same four threads, 256-token context and eight sequences as GFA08.

Default: two greedy rounds per arm, 16 output token IDs per arm. A single prompt token per lane is selected from eight fixed words, then each lane feeds back its own generated ID. The timed interval includes decode, synchronization and greedy selection (including the initial prompt-token evaluation); excludes model loading, graph memory reset, logit copying and disk writes. This measures actual generated IDs from the full model, not text quality over long prompts. Two rounds are deliberately small. GFA09_STEPS=3 or 4 increases the sample. GFA09_ORDER=shared-first reverses the default ordering. GFA09_BASELINE=stock or packed restricts the default three-arm run.

The default measures Stock8 (unchanged native dispatch), Packed8 (same eligible geometry and quantizer, native x86 dot independently per lane), and Shared8 (shared packed weights and scales across eight lanes). Restrict the dispatch to regular contiguous 2D Q4_K weights, eight F32 activation lanes, F32 outputs and compatible work area. The existing engine handles all other operators. The AVX2/FMA kernel reproduces the native x86 dot reduction order, including Q8_K scales and Q4_K minima. It checks one output row per participating thread per eligible operation against the native dot, counting exact checks. An assertion failure stops the run. Packed8 uses the same shape and dispatch with no weight unpack sharing, so exact full-logit comparison against Packed8 is required.

Stock may choose a different native tiled implementation. Stock equivalence is evaluated separately and must not be inferred from exact Packed8. Greedy agreement alone is not a proof of bitwise equivalence. After a divergent token later logits may be for different prefixes; first-round difference is separately printed. A failed stock greedy check disqualifies stock acceleration claims even if Packed8 passes. A completed run reports both statuses.

Aggregate tokens/s = 8 * rounds / cumulative timed seconds; per-stream rate = rounds / cumulative seconds. Neither is single-user batch-one speed. Shared8 is inactive for batch one. Model loading, text detokenization and external API overhead are not measured. One short run, fixed order, and a single prompt fixture do not establish general performance. Swap and file caching can bias the comparison; reverse order only if results warrant it.

The script checks for >=6 GiB free SSD and <4 GiB used swap before loading, and polls every ten seconds during inference. It aborts at <4 GiB free disk or >=4 GiB swap used. These provisional safeguards are not a guarantee against memory pressure. Output is saved in runs/gfa09/run.*. Check engine.log only if there is an error. Keep all generated files out of Git.

## Local preflight

Compiled using the existing Intel Mac GFA08 object files in temporary storage. Tested the three-arm harness on local SmolLM2-135M Q4_K_M, two rounds across eight streams. Shared8 dispatched 32 native calls and passed 1,024 sampled exact native dots. Packed8 and Shared8 matched all 16 greedy IDs and all 786,432 logit bits. Stock8 versus Shared8 matched 15/16 greedy IDs; first-round maximum logit difference was 0.330751419. Therefore the stock speed ratio is **not qualified** on that smoke fixture. Tiny-model timings are not Glimmer results and are deliberately not promoted. That smoke test preceded the full Glimmer measurement below.

## Recorded Glimmer generation

Two rounds of eight independent streams produced 0.1484 aggregate tok/s with Stock8, 0.1624 with Packed8 and 0.1567 with Shared8. Shared8 matched Packed8 on 16/16 IDs and 3,232,768/3,232,768 logits, but failed the Stock8 comparison (15/16 IDs and 2/3,232,768 logit bits). The 1.056× Stock8 ratio is not an exact-stock speedup. See `evidence/gfa09/report.txt` and `provenance.txt`. The current runner skips the former automatic full-checkpoint digest; the operator sources match the original run.
