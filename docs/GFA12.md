# GFA12 | Single-user Glimmer 1.5 CPU verification

29 December 2026 · Intel MacBook Pro · 8 GiB · four compute workers · one sequence

## What this experiment tests

Can a deterministic Rust proposer reuse the end of the current prompt and amortize one model read over many consecutive greedy decisions? This is a full Muse Glimmer 1.5 30B INT4 Q4_K decode experiment. It uses the pinned llama.cpp backend built through Ollama, outside the installed server. It does not measure an HTTP API, multiple users, stochastic sampling, or general chat.

The deliberately favorable fixture is the four color words red, blue, green and yellow repeated five times, including leading spaces. Tokenization with model special tokens yields 21 IDs. Both engines prefill the first 20. The final pending input starts the timed decode. Because this is a repeating sequence, a very simple predictor can succeed. A second fixture named story is provided for a less predictable comparison.

## Recorded results

**The model generated 24 consecutive tokens in 15.220 seconds on the repeating-colors prompt.** That is 1.576896 tokens per second after prefill. All 23 proposals were accepted and the model supplied the last token. The longest stock reference was three decisions. On the matched three-token test, using a 24-position verification pass reduced decode time from 145.089 to 15.368 seconds, a **9.44×** speedup. This test does not establish 14×, 20× or 40× general generation speedups.

| Method | Decisions | Full passes | Seconds | Tokens/s | Comparison |
|---|---:|---:|---:|---:|---|
| Unmodified CPU backend | 3 | 3 | 145.089 | 0.020677 | Reference |
| Stream one position | 3 | 3 | 43.967 | 0.068234 | 3.30× stock |
| Stream 24, cap output at 3 | 3 | 1 | 15.368 | 0.195212 | 9.44× stock |
| Stream 8 | 24 | 3 | 45.101 | 0.532134 | Three groups |
| Stream 16 | 16 | 1 | 15.237 | 1.050055 | One group |
| Stream 24 | 24 | 1 | 15.220 | 1.576896 | 2.96× the 8-position run at equal length |

All five candidate arms matched the stock prefix of three IDs and 606,144 float32 logits bit for bit. Width 16 agreed with the first 16 width-24 decisions and all 3,232,768 corresponding logits. Width 8 reproduced all 24 decisions and all 4,849,152 logits of the width-24 pass. Both wider replay paths share the same backend. Only the first three decisions have independent stock validation.

The 24-position decode returned a group after 15.220 seconds. With the measured 14.772-second streamed prefill, that is approximately 29.99 seconds for the prompt plus one group, excluding model initialization. The single-user stream consumed about 14.92 GB of OS-accounted reads per round. With no successful proposal, one full traversal is still required for one generated decision. Treat all numbers as a short, single-host screen. No nonrepetitive Glimmer workload was measured.

### Run history and limits

The first stock run requested four decisions. A cumulative 512 MiB system swap-out limit stopped it after three. The capped candidate completed its 24-position pass, committed three tokens and hit the same guard before the next arm. Those completed records are under `evidence/gfa12/pilot`. The initial stock error was captured separately from stdout. The stock timing sum comes from the three completed steps. Its original raw score file remains local and its digest is in `environment.txt`.

For the extended replay, the guard measured swap-out growth between checks, with additional checks for at least 15% reported system memory headroom and more than 4 GiB free disk. The original three-stock-decision reference was reused. The replay finished all four arms. The per-call limit permits larger cumulative system swap activity. Keep the machine idle when measuring and stop if the system becomes unresponsive. The setup uses the same original model, vector arithmetic, thread count, positions and greedy sampler. The recorded timing order was stock first, then the capped trial, then the extended trial with restored prompt state between widths. Binaries were built against the existing pinned runtime. The full checkpoint hash was not recomputed for these runs.

`evidence/gfa12/extended.txt` preserves the machine output. `pilot/source` records the earlier guard and capped comparison. The consolidated launcher defaults to three stock decisions and the extended replay. It was assembled around the tested binaries. The commands below reproduce the configuration without intentionally triggering either early stop.

## Reproduce from this directory

Intel macOS with AVX2, FMA and F16C, Xcode command line tools, Rust, Bash and CMake with Unix Makefiles are required. The build reuses two CPU translation units from the pinned runtime source with a private hook. Use a path with no spaces for the CMake build. No installed libraries or model files are overwritten.

Review the recorded results first. The audit checks source hashes, comparison counts and timing arithmetic. It does not run inference.

```bash
bash scripts/gfa12.sh review
bash scripts/gfa12-audit.sh
```

Obtain the Ollama source at revision `f15458bf676886a48e2d8792f8cf6735fae19794` in `vendor/ollama-gfa08`. The build reads its server CMake configuration, which fetches llama.cpp b13448 at `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` and applies Ollama's compatibility patches. A complete existing build can instead be selected with `GFA12_ENGINE` pointing to the directory containing `bin` and `_deps`. An existing source checkout may be selected with `GFA_OLLAMA_SRC`. The following optional setup creates a separate dependency directory without changing the TensorTot branch.

```bash
mkdir -p vendor
git clone --depth 1 --branch v0.40.24 https://github.com/ollama/ollama.git vendor/ollama-gfa08
bash scripts/gfa12.sh build
```

The model is Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf from meta-models/Muse-Glimmer-1.5-30B-GGUF at revision 916bf4e. Place it under models or Downloads, or set GFA_MODEL. The external checkpoint is 15,686,273,440 bytes. Its expected SHA-256 is `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`. The supplied helper optionally obtains it through the Hugging Face CLI with the user's own access. For an existing file use verify instead. The manual verification reads the whole file once.

```bash
bash scripts/glimmer-model.sh download
```

```bash
bash scripts/gfa12.sh verify
bash scripts/gfa12.sh run
```

The default run records three stock decisions and then performs the extended comparison. Expect several minutes, high memory pressure and roughly 15 GB read per pass. The launcher stores generated scores locally under runs/gfa12 and builds under build/gfa12. Keep these out of version control. The script checks file identity, fixture and source fingerprints when resuming a completed stock run. It excludes the checkpoint digest from automatic timed runs.

| Setting | Behavior |
|---|---|
| GFA12_WIDTH=extended | Test target windows 24, 16, 8, then one. The first and third arms aim for 24 decisions, the second for 16, and the last for the stock reference length up to four rounds. Each arm has a four-round cap. |
| GFA12_WIDTH=24 | Cap output at the saved reference length. Compare width 24, then 16, then one on the same prefix. |
| GFA12_WIDTH=16 or 8 | Test the selected maximum and the single-input stream on the matched reference length. |
| GFA12_WIDTH=1 | Only the stream-only control against stock. |
| GFA12_STEPS | Stock decisions, 1–32. Default 3. For a full 24-versus-24 stock validation use 24 with the matched width 24 mode. That is much more expensive. |
| GFA12_FIXTURE | repeat by default. story uses an open-ended fishing story. No cached earlier reply or reference answer enters the proposer. |

For the short matched comparison, use the first command below. The second is a separate, optional nonrepetitive test.

```bash
GFA12_WIDTH=24 GFA12_STEPS=3 bash scripts/gfa12.sh run
```

```bash
GFA12_FIXTURE=story GFA12_WIDTH=16 GFA12_STEPS=3 bash scripts/gfa12.sh run
```

To reuse a completed stock reference, run stock once and invoke trial with the printed run directory as its second argument. Use the same fixture, model and decision count. A changed build or incomplete reference is rejected. The output comparison is strict. A logit or ID difference disqualifies the affected comparison.

## How it works

1. The pinned CPU path disables tiled matrix multiplication for both arms. GFA11 found that the single-input vector-dot order differs from the tiled batched order. The stock executable links the original backend and emits raw float32 logits and greedy IDs. Raw reference scores are used only for checks.
2. The Rust draft function scans suffix lengths 12 down to 2 and finds the latest earlier occurrence. It cycles the intervening continuation across the window. Without a match it requests one position. Its only inputs are committed integer IDs and a width. This is a suffix lookup, not a frustum predictor.
3. A causal batch consists of the pending input plus candidate IDs. The target contributes one greedy decision per position. A mismatch emits the target correction, truncates the rest, and trims rejected KV positions. The harness checks the KV endpoint and restores the prefix between arms. The all-accepted workload does not test rejection recovery on Glimmer.
4. The backend looks up each Q4_K tensor by name, dimensions and validated file range. It preads original bytes into alternating 6 MiB buffers with F_NOCACHE. One reader fetches the next tile while the workers process the current tile. GFA10 FoldPacked handles groups of eight and stock vector dots handle remaining columns. Every full traversal must cover 417 calls and 14,911,064,064 logical weight bytes. The CPU adapter contains all floating-point model arithmetic. The GGUF stays unchanged.
5. Decode timing includes draft selection, batch execution, greedy selection, KV trimming and the position check. It excludes model loading, prefill, audit comparisons, guards and printing. Target scores for a batch become available together. The reciprocal of throughput does not describe time to first token.

## GFA08–11 replication

The default GFA12 run needs no saved GFA08 capture. For historical comparisons, GFA08 generates one from the same model. A fresh build of GFA10 uses the existing pinned CPU build. Supply the printed capture folder through GFA_CAPTURE for GFA11. The portable GFA11 path checks the archived source and the two regenerated activation hashes. GFA11_ARCHIVE=1 also requires the original machine-specific run folders and binary hashes. The optional SmolLM2 tests require the separate file and digest named in scripts/gfa11.sh.

```bash
GFA_OLLAMA_SRC="$PWD/vendor/ollama-gfa08" bash scripts/gfa08.sh
bash scripts/gfa10.sh check
bash scripts/gfa11.sh review
```

Use `GFA_CAPTURE` with the newly printed capture directory for the slice, fresh or wide modes. See the included GFA11 report for the distinction between projected throughput and live generation.
