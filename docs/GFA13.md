# GFA13 | Window24 across three CPU models

GFA13 asks whether GFA12's best repeating-colors result transfers to Qwen3-32B Q4_K_M, SmolLM2-135M-Instruct Q4_K_M and TinyStories 15M Q4_0. Each test uses the checkpoint's own tokenizer and compares the same number of committed greedy tokens from a single sequence. Stock here means the unmodified CPU backend from Ollama's pinned llama.cpp build, run directly. The measurements exclude the Ollama service, GUI and HTTP overhead.

## Reproduction

Use an Intel Mac with AVX2, FMA and F16C, macOS command line tools, CMake 3.24 or later, Git, a recent Rust toolchain and Bash. Use a checkout path without spaces. The [source snapshots](../third_party/gfa13/README.md) and the original GFA08, GFA10 and GFA12 sources are tracked. The default build is offline. It requires neither an Ollama installation nor a previous benchmark folder.

Read the recorded results first. This command needs no model or compiler.

```bash
bash scripts/gfa13.sh review
```

Put these exact GGUF files in `models/` or `$HOME/Downloads/`. The [manifest](../native/gfa13/models.tsv) freezes filename, byte count, vocabulary and SHA-256. The loader checks the digest before each model session and verifies the file identity around both processes. Downloading models is a separate step.

| Selector | Checkpoint | Bytes | Optional path override |
|---|---|---:|---|
| tiny | stories15M-q4_0.gguf | 19,077,344 | TINY_GGUF |
| smol | SmolLM2-135M-Instruct-Q4_K_M.gguf | 105,454,432 | SMOL_GGUF |
| qwen | Qwen3-32B-Q4_K_M.gguf | 19,762,149,024 | QWEN_GGUF |

Run all three with one command from the repository root.

```bash
bash scripts/gfa13.sh run
```

For one model, pass its selector as the second argument. The `small` selector runs both small models. The separate `verify` and `build` actions are optional. The `stock` and `trial` actions run one arm only. They produce raw evidence and cannot establish speedup alone.

```bash
bash scripts/gfa13.sh run small
bash scripts/gfa13.sh run qwen
```

The Qwen stock run can take tens of minutes on an 8 GiB Intel laptop. A 24-token stock run plus prefill traverses about 483 GB of logical projection data, even though the GGUF is only 19.76 GB. Keep other heavy programs closed, leave ample swap space and avoid background compilation. The GFA13 harness checks available disk space above 3 GiB and at least 15% reported system memory headroom before loading, before prefill and between decode calls. It stops at 512 MiB of new system swap-outs between checks, tightened to 256 MiB below 4 GiB free on this 4 KiB page host. The checks cannot interrupt a decode already in progress. A stop leaves the completed raw records and suppresses any full-length speedup. No caches are purged. Weights are opened read-only.

## What is timed

1. Both programs load the same GGUF with mmap, CPU only, four workers, one sequence, context 256, batch and microbatch 64. Extra repacking and the optional tiled matrix path are disabled in both. This reproduces the GFA12 settings. Other backends and default server settings can perform differently.
2. The exact text is ` red blue green yellow` repeated five times, with one leading space per repetition. Both arms tokenize with model special tokens, using no chat template. All but the final pending token are processed during prefill.
3. The stock process feeds one pending token per step, synchronizes, then greedily selects the first maximum. The trial process uses GFA12's unmodified Rust suffix predictor, with a maximum batch of 24 positions capped by the remaining output budget. Only committed history enters the predictor. With no matching suffix it returns one input. It proposes at most 23 future IDs per batch.
4. The target evaluates each proposed batch causally. Only the matching prefix plus the target's next decision can be emitted. On a miss it removes uncommitted KV positions and checks the resulting position. Both processes stop at end-of-generation or the token cap. Each process writes its own raw scores, with no reference supplied to the predictor or trial.
5. Decode timings include prediction, target evaluations, synchronization, greedy decisions and any speculative KV cleanup. Loading, prefill, writing files, logging, guard checks and subsequent comparisons are excluded. The second ratio adds each arm's own prefill time. Neither number includes process startup. A batch is available together at the end of the round.
6. The comparison reads the two ID lists, checks score file sizes and compares the entire finite float32 score streams byte for byte. It records digests only after those checks. The [report script](../scripts/gfa13-report.sh) recomputes ratios from integer microsecond totals and checks counters. `review` verifies the archived text and paired hashes. A fresh `run` is required to compare the actual regenerated float arrays.

## What each model exercises

| Model | Weight access in the trial | Q4_K projections | Other projections |
|---|---|---:|---|
| TinyStories | Resident | 0 | Native Q4_0 and Q8_0 kernels |
| SmolLM2 | Resident | 16 | Native paths for the remaining mixed types |
| Qwen3 | Two alternating 6 MiB read buffers | 384 | 65 Q6_K projections streamed with the original Q6_K vector dot |

The Q4_K hook runs GFA10 FoldPacked on groups of eight positions and the native dot product on remaining columns. The Qwen adapter extends GFA12's reader to Q6_K because this checkpoint mixes formats. Embedding lookup stays with the backend. The trial checks per-pass hook calls and logical byte totals against the GGUF directory. TinyStories measures proposal and verification alone. No Q4_K speedup can be attributed to it.

## Evidence and limits

Raw runs go under `runs/gfa13/run.*/` and are ignored by Git. The small model runs use both orders to expose timing noise. Qwen uses one trial followed by stock to limit disk traffic. Each arm runs in its own process. Exact token counts, accepted and offered proposals, individual microseconds and logit hashes are retained in [evidence/gfa13](../evidence/gfa13/). The score arrays and binaries stay out of Git.

The earlier 83.1× headline divided Glimmer's best 24-token rate by a historical incremental-token rate. GFA12's matched three-token comparison was 9.44×. The distinction matters when interpreting new measurements. A repeated prompt can benefit speculative decoding far more than normal chat. This experiment establishes performance only for the specified fixture and hardware.

### Archived results on this machine

The two small-model timings for each order were collected in separate sessions with matching executable hashes. Pooled rates use total tokens divided by total decode time. Both models passed complete ID and bitwise score checks in both orders. The second order reversed the apparent gain in the first. These short measurements do not establish a repeatable advantage.

| Model | Stock first | Trial first | Pooled stock tok/s | Pooled Window24 tok/s | Pooled ratio |
|---|---:|---:|---:|---:|---:|
| TinyStories | 1.060× | 0.826× | 669.03 | 619.39 | 0.926× |
| SmolLM2 | 1.124× | 0.664× | 129.76 | 113.02 | 0.871× |

The Qwen stock process ended after 19 decisions. Window24 completed 24. The first 19 IDs and 2,886,784 score values were compared byte for byte. The archive includes the two prefix hashes. The [partial reader](../scripts/gfa13-prefix.sh) is confined to reviewing this archive. The full benchmark still rejects incomplete comparisons. The earlier disk and swap stops are preserved separately and excluded from timing.

See [the Qwen experiment plan](QWEN_EXPERIMENTS.md) for the timing budgets, operator measurements and proposed follow-ups.
