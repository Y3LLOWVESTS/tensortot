# TensorTot

**Muse Glimmer 1.5 30B generated 256 tokens at 4.2355 tokens/s on a 2019 Intel MacBook Pro with 8 GiB of RAM.** The 14.61 GiB checkpoint exceeded physical memory. On a repeating prompt, two passes through the model were enough to commit the entire continuation. Including prefill, throughput was **3.436 tokens/s**.

[Run Glimmer 1.5](#run-glimmer-15) · [Run Qwen3-32B](#reproduce-gfa20) · [Earlier Glimmer GFA12](#reproduce-gfa12)

| CPU benchmark | GGUF size | Positions per pass | Decode | Including prefill |
|---|---:|---:|---:|---:|
| [Glimmer 1.5 30B INT4 Q4_K](evidence/glimmer-gfa20/rounds.tsv) | 14.61 GiB | 128 | **4.2355 t/s** | 3.436 t/s |
| [Qwen3-32B Q4_K_M](evidence/gfa20/cache126/rounds.tsv) | 18.40 GiB | 256 | **3.2081 t/s** | 2.437 t/s |

TensorTot targets machines where the model exceeds RAM and repeated weight reads are expensive. On both runs, the prompt was five repetitions of ` red blue green yellow`, including the leading space. The Rust proposer extends a repeating suffix. The target model checks the proposals together, so many tokens can share a weight read. Unpredictable continuations require more passes. These are favorable repeat benchmarks, and everyday conversation can be much slower.

## Flagship · Glimmer 1.5 GFA20

The Glimmer run used four CPU workers, an internal SSD and **no retained weight tiles**. Each pass evaluated 128 positions, accepted 127 proposals and supplied one additional target decision. The two passes read 29.84 GB in total during decode. The recorded decode took 60.441058 seconds and prefill took 14.062633 seconds. Setup, model loading, guard checks and evidence comparison are excluded.

This is a completed reference run. The launcher checks the prompt, all 256 generated IDs, stop condition, pass counts and recorded timings. Independent full-logit agreement for Glimmer at this width remains unverified. The [three width-256 attempts](evidence/glimmer-gfa20/guard-stops.txt) exceeded the system swap limit. Their timings are excluded. Qwen’s separate logit comparison appears below.

## Run Glimmer 1.5

From a checkout containing `scripts/glimmer-gfa20.sh`, review the [archived result](evidence/glimmer-gfa20/line.txt) without installing the model.

```bash
bash scripts/glimmer-gfa20.sh archive
```

For inference, use Intel macOS with AVX2/FMA, Apple command line tools, Rust, CMake 3.20 or newer and a checkout path without spaces. Allow more than 4 GiB free after downloading, plus room for the build and swap. Close memory-heavy programs before starting.

1. Obtain [Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) under the model’s access terms. The recorded file is 15,686,273,440 bytes. No projector or separate draft model is required.
2. Put it in `$HOME/Downloads/` or `models/`, or set `GLIMMER_GGUF` to its absolute path. The launcher checks size and metadata without hashing the model.
3. Run the following from the repository root. The launcher builds a private CPU adapter from bundled sources. It needs neither a Qwen checkpoint nor an earlier run.

```bash
bash scripts/glimmer-gfa20.sh
```

A successful run reports 256 tokens, 254/254 accepted proposals and matching archived IDs. Timing varies by machine. The launcher stops after the 128-position reference. It never launches the wider trials. If a memory guard trips, let pressure subside before starting a fresh run. Guards check between calls and after decode.

Review the last successful local run with the following command.

```bash
bash scripts/glimmer-gfa20.sh review
```

Local evidence stays under `runs/glimmer-gfa20/`, including about 197 MiB of raw logits per completed run. The repository includes compact records only. The review command checks IDs and recomputes rates from the saved measurements.

## Qwen3-32B GFA20

**Qwen3-32B on an 8 GiB Intel MacBook Pro achieved 3.2081 committed tokens/s on a repeating prompt.** The 18.40 GiB checkpoint is 2.30 times the machine’s physical memory. The CPU verified 256 output tokens in one pass through the model. Including prompt processing, throughput was **2.437 tokens/s**.

[Reproduce Qwen GFA20](#reproduce-gfa20) · [Recorded results](evidence/gfa20/summary.txt) · [Exact comparison](evidence/gfa20/cache126/compare.tsv) · [Earlier Glimmer benchmark](#reproduce-gfa12)


TensorTot is a Rust-led inference research project inspired by the [K8DNZ](https://github.com/Y3LLOWVESTS/K8DNZ) Cadence Algorithm. We study how far modest hardware can go when **the model is too large to stay in RAM**. In this regime an SSD may have to supply much of the model again for each new token. TensorTot streams quantized weight tiles in order and uses each tile across several proposed positions while it is in memory.

The benchmark prompt is ` red blue green yellow` repeated five times, including the leading space. The Rust proposer recognizes the repeated suffix. The full model evaluates the pending token and proposed continuation under causal attention. It accepted **255 of 255 proposals** and supplied the last decision itself. The model weights stayed unchanged.

| Recorded configuration | Decode passes | Process reads during decode | Decode tokens/s | Including prefill |
| --- | ---: | ---: | ---: | ---: |
| [128 positions, no cache](evidence/gfa20/ref128/rounds.tsv) | 2 | 38.69 GB | 2.7396 | 2.114 |
| [256 positions, 48 MiB](evidence/gfa20/cache48/rounds.tsv) | 1 | 19.30 GB | 3.1186 | 2.231 |
| **[256 positions, 126 MiB](evidence/gfa20/cache126/rounds.tsv)** | **1** | **19.22 GB** | **3.2081** | **2.437** |
| [256 positions, 384 MiB](evidence/gfa20/cache384/rounds.tsv) | 1 | 18.97 GB | 3.2068 | 2.397 |

**The two largest caches finished just 34 milliseconds apart.** We feature 126 MiB because it reached the same practical speed with less memory. Its 79.796963 s decode and 25.230130 s prefill give a **1.171× decode rate** and **1.153× including prefill** versus the local 128-position reference. Width, cache size and reference sample capture differed. The [uncached width-256 run](evidence/gfa20/base256-stop.txt) exceeded the final swap limit, so these results cannot isolate the cache benefit.

All completed cache configurations matched the reference’s stop condition, 256 token IDs and every bit of 38,895,616 float32 logits. This comparison uses TensorTot’s own reference. There is no matched 256-token stock Ollama measurement here.

### What to expect on other prompts

**Prediction accuracy determines how many decisions can share each weight read.** A failed prediction ends the accepted prefix and the next pass has to read the weights again. In the [six-token GFA24 diagnostics](evidence/gfa20/summary.txt), code reached 0.1368 tokens/s and a story reached 0.0533. The story accepted one of six proposals. These short trials illustrate why 3.2081 tokens/s is a favorable repeat benchmark. We have no evidence for the same gain in everyday chat or when weights fit in memory.

## Reproduce GFA20

Use Intel macOS with AVX2 and FMA, Apple command line tools, Rust, CMake 3.20 or newer, and a checkout path without spaces. The recorded machine was a 2019 13-inch MacBook Pro with a Core i5-8257U, four CPU workers, 8 GiB RAM and an internal SSD. Allow space for the checkpoint, build and swap. The runner requires more than 4 GiB free before each trial.

1. Clone the revision containing this README. From its root, inspect the archived results without loading a model.

```bash
bash scripts/gfa20-review.sh
```

2. Download [Qwen’s Qwen3-32B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-32B-GGUF/blob/main/Qwen3-32B-Q4_K_M.gguf) separately. Put the 19,762,149,024-byte file in `models/` or `$HOME/Downloads/`. Set `QWEN_GGUF` to an absolute file path for another location. The [model catalog](native/gfa13/models.tsv) records the original identity. The launcher checks size and metadata without hashing the checkpoint.

3. Run the 128-position control and 126 MiB candidate. The first invocation builds a private CPU runtime from [bundled source snapshots](third_party/gfa13/README.md). No Ollama server or prior run is required.

```bash
bash scripts/gfa20-24.sh flagship
```

To include the 384 MiB run, choose `bash scripts/gfa20-24.sh pair` instead. Both modes select the original settings from [plan.tsv](native/gfa20/plan.tsv) and omit unrelated trials. A bare invocation starts the longer research batch. The focused runs use a different order from the original batch, so expect timing variation.

4. Read the compact report with `bash scripts/gfa20-24.sh review`. Look for `256t`, `p=1 w=256 hit=255/255`, `ref128=EXACT` and the requested cache size. The focused runner also checks the archived prompt and generated IDs. Each machine regenerates its own raw reference logits. Full vectors remain local under `runs/gfa20-24/`.

If a memory guard stops the run, close other heavy applications and use `bash scripts/gfa20-24.sh resume` when pressure subsides. The guard checks between calls and after the final decode. Timings exclude setup, model loading, guard checks and evidence comparison. [More about the runner and metrics](docs/GFA20-24.md).

## Earlier benchmark · GFA12 — Glimmer 1.5 30B on 8 GiB RAM

**24 consecutive model-committed tokens in 15.220 seconds — 1.576896 tokens/s — on a 2019 Intel MacBook Pro using only its CPU and internal SSD.**

That is approximately **83.1× the earliest recorded GLIMMER01 single-user throughput**. Relative to the early rounded recollection of one token every 55 seconds, it would be **86.73× (approximately 87×)**. The latter is an illustrative ratio, not a separately measured result.

The checkpoint is the original **Muse Glimmer 1.5 30B INT4 Q4_K** GGUF, 15,686,273,440 bytes (14.61 GiB), nearly twice the machine's installed memory. GFA12 does not replace, retrain, compress further or distribute those weights. It runs the complete 52-layer target model, evaluates causal positions in groups and commits only decisions made by the target.

| Glimmer metric | Recorded value |
|---|---:|
| Peak measured committed generation | **1.576896 tokens/s** |
| Tokens committed in the best pass | **24** |
| Decode time for that pass | **15.219770 s** |
| Accepted proposed continuation tokens | **23/23** |
| Historical GLIMMER01 reference rate | ~0.01896 tokens/s (52.7 s/additional token) |
| Historical throughput comparison | **~83.1×** |
| Directly matched GFA12 stock comparison | **9.441×**, 3 decisions vs 3 |
| Independent stock prefix agreement | **3/3 token IDs; 606,144/606,144 float32 logit bits per arm** |
| Full width-8 vs width-24 replay agreement | **24/24 token IDs; 4,849,152/4,849,152 logit bits** |
| Arithmetic / hardware | CPU only, four compute workers, original Q4_K |

[Reproduce GFA12](#reproduce-gfa12) · [Recorded benchmark summary](evidence/gfa12/summary.txt) · [Extended raw report](evidence/gfa12/extended.txt) · [Technical report](docs/GFA12.md)

### What the speedup means

The peak was obtained on a deliberately favorable prompt: the words `red blue green yellow` repeated five times, tokenized into 21 IDs including the model's special token. The proposer found a repeating suffix and the target accepted every proposed continuation in the width-24 pass. This is real causal model generation, **not** autonomous draft throughput or a playback of a saved target answer.

The historical GLIMMER01 baseline comes from a successful two-token CPU generation in which one additional token took approximately 52.7 seconds. It is documented in [GLIMMER02](docs/GLIMMER02.md) and [GFA11](docs/GFA11.md). Comparing decode rates across those different trials gives:

- Recorded historical baseline: `1.576896 × 52.7 = 83.10×`.
- Rounded 55-second baseline: `1.576896 × 55 = 86.73×`.
- GFA12 short stock reference rate: `1.576896 ÷ (3 / 145.089) ≈ 76.26×` as a **rate comparison**, not a measured equal-length speedup.
- Directly matched three-token GFA12 experiment: `145.089 / 15.368 ≈ 9.44×`.

**83.1× is the strongest historical throughput comparison supported by the documented early baseline; 9.44× is the independently stock-checked equal-output-length acceleration demonstrated by GFA12.** The 24-token run has independent stock validation for only its first three decisions. Its complete 24-token equality is against another streamed schedule using the same backend, not a separate 24-token stock run. Neither historical ratio establishes a general chat, arbitrary-prompt, per-token latency or statistically repeated speedup. The observed peak exceeds the original 10× target and later 14× and 20× targets as a rate comparison; those targets have not been established for matching general-purpose workloads.

### Measured results

All decode timings below exclude model initialization and prefill. Rates count committed decisions, not proposed or rejected positions. The stock reference uses the original pinned CPU backend, with tiled matrix multiplication disabled to match the candidate's vector-dot arithmetic.

| Experiment arm | Committed tokens | Full target passes | Decode time | Committed tokens/s |
|---|---:|---:|---:|---:|
| Stock CPU | 3 | 3 | 145.089 s | 0.020677 |
| Stream one position | 3 | 3 | 43.967 s | 0.068234 |
| Stream width 24, output capped at 3 | 3 | 1 | 15.368 s | 0.195212 |
| Stream width 8 | 24 | 3 | 45.101 s | 0.532134 |
| Stream width 16 | 16 | 1 | 15.237 s | 1.050055 |
| **Stream width 24** | **24** | **1** | **15.220 s** | **1.576896** |

- Streaming one position demonstrated **3.30×** against stock at the same three-token length.
- Width 24 with the three-token cap demonstrated **9.44×** at the same length.
- Width 24 completed the same 24-token continuation **2.96× faster** than width 8, with exact equality across all 24 target decisions and their logits.
- Width 16 matched the first 16 width-24 IDs and all 3,232,768 corresponding logit bits.
- Each actual traversal reported exactly 417 Q4_K calls covering 14,911,064,064 logical weight bytes; measured OS-accounted reads were approximately 14.92 GB per round.

The original stock pilot requested four decisions but a system swap-out guard stopped it after three. The later extended experiment reused that completed reference. The capped pilot and extended run are preserved separately. All five recorded candidate arms matched the three available stock decisions and every stock logit bit. There is no independently measured 24-vs-24 stock result yet.

The peak corresponds to approximately 0.634 seconds of **amortized decode time per committed token**. The 24-token group became available after 15.220 seconds, not one token every 0.634 seconds in real time. With the measured 14.772-second streamed prefill, the prompt plus first output group took approximately 29.99 seconds, excluding model initialization.

### Why this is possible on a memory-constrained laptop

A normal one-token-at-a-time traversal of a checkpoint larger than RAM repeatedly moves much the same weight data through memory. GLIMMER02 measured about 13.122 seconds to sequentially scan the model file on this host, independently of inference. That observation explains why eliminating redundant traversals matters at least as much as optimizing individual arithmetic operations.

GFA12 combines four techniques:

1. **Deterministic proposal.** A small Rust routine looks only at already committed integer token IDs. It searches suffix lengths 12 through 2 for the latest previous occurrence and proposes the intervening continuation. With no match, it falls back to one position. It does not read stock scores, a reference answer, external text or teacher tokens.
2. **Causal target verification.** The pending input and candidate IDs form one ordered causal batch. The original target model calculates a greedy decision at each position. A proposal is accepted only when it equals the target decision. On a mismatch, the target correction is committed, the invalid suffix is discarded and rejected KV positions are trimmed. The harness checks the logical KV endpoint. The all-accepted Glimmer fixture does not establish rejection recovery on this large model.
3. **Bounded explicit weight streaming.** The native adapter validates tensor names, dimensions and byte ranges, then reads each tile from the unchanged GGUF into alternating 6 MiB staging buffers. An ordered reader overlaps the next tile with computation by four CPU workers. macOS `F_NOCACHE` is requested. Read-byte counters measure OS-accounted I/O, not physical SSD/NAND traffic.
4. **Shared exact packed arithmetic.** GFA10's FoldPacked kernel evaluates groups of eight inputs against the same packed weight blocks; residual columns use the stock vector-dot path. Distinct causal positions retain their own state. Both benchmark arms disable tiled matrix multiplication because the earlier experiments found that its reduction order could differ from the vector reference.

For the successful width-24 pass, one full verified traversal advanced the sequence by 24 decisions, rather than traversing the model 24 separate times. It is an amortization strategy: when proposals fail often, fewer positions are committed per traversal and the throughput advantage shrinks. A single decision still costs a full pass. The proposal mechanism here is a deterministic suffix lookup, **not** the complete K8DNZ frustum predictor or a new trained model.

## Reproduce GFA12

### 1. Requirements and scope

The recorded machine was a **2019 13-inch Intel MacBook Pro** with a Core i5-8257U, 8 GiB RAM, Intel Iris Plus Graphics 645 and an internal SSD. The GFA12 GPU is unused.

- Intel x86_64 macOS with AVX2, FMA and F16C; recorded macOS 15.7.7.
- Rust (tested with `rustc 1.96.1`), Bash, Git, CMake with Unix Makefiles, Apple Clang (recorded 17.0.0) and Xcode Command Line Tools.
- Enough free SSD space for the ~15.7 GB checkpoint, external build dependencies, build products and working space. Maintain more than 4 GiB free **during** the test; leave substantially more before downloading or compiling.
- Allow high memory pressure and repeated multi-gigabyte reads. Close unnecessary apps, connect power, and stop if the machine becomes unresponsive.
- An installed Ollama server, Python, CUDA, a Metal GPU, TinyStories weights or a prior TensorTot run are **not** required for GFA12. The harness builds and links the pinned backend separately; it does not modify installed Ollama or overwrite the original model.
- The present adapter targets the recorded Intel macOS environment; other CPU architectures, operating systems, checkpoints and sampling methods have not been qualified.

Use a repository path without spaces for the CMake build.

### 2. Acquire a checkout containing GFA12

```bash
git clone https://github.com/Y3LLOWVESTS/tensortot.git
cd tensortot
test -f scripts/gfa12.sh
test -f scripts/gfa-repro-check.sh
git rev-parse HEAD
```

If the first two file checks fail, your checkout predates GFA12. Obtain the repository revision containing GFA08–12 before continuing. A local development checkout or the separately supplied GFA12 research kit can be used; do not assume an older public revision contains the new sources. A complete GFA12 checkout contains `native/gfa08`, `native/gfa10`, `native/gfa12`, the GFA12 scripts and `evidence/gfa12`. Record the Git revision used in your report.

On an existing checkout, run from that root. No branch switch or changes to an installed engine are required.

If the separately distributed research kit is available instead of the integrated repo, extract it into a fresh directory and verify its distribution inventory:

```bash
mkdir -p tensortot-gfa12-reproduction
cd tensortot-gfa12-reproduction
unzip -q "$HOME/Downloads/TensorTot_GFA12_Kit.zip"
cd TensorTot_GFA12_Kit
shasum -a 256 -s -c GFA12_SHA256SUMS
```

Replace the ZIP path if necessary. Continue with the GFA12 review, audit, dependency build, checkpoint verification and run steps below. The integrated repository-wide `gfa-repro-check.sh` is specific to the full repository; the standalone kit uses its own distribution checksum manifest. The kit does not include the external model or CPU runtime.

### 3. Review the archived benchmark without downloading a model

```bash
bash scripts/gfa12.sh review
bash scripts/gfa12-audit.sh
bash scripts/gfa-repro-check.sh
```

The first command prints the recorded summary. The second checks the GFA12 source fingerprints, timing arithmetic, traversal coverage and comparison counts in the archived reports. The third verifies the complete GFA08–12 static source/evidence inventory and runs the GFA12 audit. These are lightweight archival checks, not fresh model inference.

Expected audit markers:

```text
GFA08–12 source and evidence inventory PASS
Recorded traversal counts, timings and comparison totals PASS
```

### 4. Build the pinned CPU runtime

The GFA12 launcher uses the original Ollama CPU build and links an isolated copy of two modified CPU translation units for its streamed trial. The Ollama server CMake configuration obtains llama.cpp and applies Ollama's compatibility patches.

| Component | Pinned revision |
|---|---|
| Ollama | `f15458bf676886a48e2d8792f8cf6735fae19794` (`v0.40.24`) |
| llama.cpp | `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` (`b13448`) plus Ollama compatibility patches |

Install Command Line Tools with `xcode-select --install` if needed. Check the local environment:

```bash
uname -m
sw_vers
sysctl -n machdep.cpu.features machdep.cpu.leaf7_features
rustc --version
clang --version
cmake --version
```

For a fresh dependency directory:

```bash
mkdir -p vendor
git clone --depth 1 --branch v0.40.24 https://github.com/ollama/ollama.git vendor/ollama-gfa08
test "$(git -C vendor/ollama-gfa08 rev-parse HEAD)" = f15458bf676886a48e2d8792f8cf6735fae19794
bash scripts/gfa12.sh build
```

The build verifies the source pins and writes isolated binaries under `build/gfa12/`. If `vendor/ollama-gfa08` already exists, skip cloning and verify its revision. For an existing compatible Ollama source checkout, set `GFA_OLLAMA_SRC` to its absolute path. An existing complete pinned build can instead be selected with `GFA12_ENGINE` pointing to the directory containing `bin/` and `_deps/`. The initial build may fetch dependencies and take time; subsequent runs reuse the validated build.

### 5. Obtain and verify the exact Glimmer checkpoint

Download only `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), revision `916bf4e`, following the model's access and licensing conditions. No vision projector or separate DFlash2 draft checkpoint is required.

| Checkpoint identity | Value |
|---|---|
| File | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Exact size | 15,686,273,440 bytes |
| Quantization | INT4 Q4_K |
| Expected SHA-256 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |

Place the file in the ignored `models/` directory or in `~/Downloads/`. If you have the Hugging Face CLI installed and authenticated as required, the optional helper downloads the pinned file and verifies it:

```bash
bash scripts/glimmer-model.sh download
```

For an existing checkpoint at a specific location:

```bash
export GFA_MODEL="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
bash scripts/gfa12.sh verify
```

If the file is in `models/` or Downloads, the explicit environment variable is optional. Verify the checksum once before benchmarking; the timed runner deliberately does not repeat a full 15.7 GB hash on each arm. The recorded GFA12 run checked the model size but did not recompute the full hash in that run. The hash above is the required identity for fresh reproductions.

### 6. Reproduce the Glimmer experiment

Run the full **default** GFA12 comparison:

```bash
GFA12_FIXTURE=repeat GFA12_STEPS=3 GFA12_WIDTH=extended bash scripts/gfa12.sh run
```

This produces a fresh independent three-decision stock reference and then runs target widths 24, 16, 8 and 1, restoring the prompt's KV prefix between arms. It does not require a previous GFA08 activation capture, GLIMMER01 run, or saved teacher response.

The reference uses one greedy sequence, 256-token context, batch and microbatch limits of 64, four CPU threads, zero GPU layers and disabled tiled matrix multiplication in both arms. Both prefill the first 20 IDs; the 21st is the pending input. The extended widths aim to commit 24, 16, 24 and the reference length, respectively, with a four-round cap per arm.

Expect several minutes and approximately 15 GB of OS-accounted reads per full target pass. The original result was a short, favorable single-host screen; thermal state, SSD conditions, swap, background activity and proposal acceptance can affect new runs.

### 7. Reproduce the smaller matched-length comparison

```bash
GFA12_FIXTURE=repeat GFA12_STEPS=3 GFA12_WIDTH=24 bash scripts/gfa12.sh run
```

This caps committed output at the stock reference length and compares width 24, width 16 and width 1. The original width-24 capped pass evaluated 24 positions but committed just three, matching all 606,144 stock logit bits. The historical pilot used a stricter cumulative swap-out guard; the consolidated launcher uses the updated per-check guard and need not stop at the same point.

A useful optional test of a less predictable prompt is supplied, but its results were measured separately from the Glimmer repeat benchmark.

```bash
GFA12_FIXTURE=story GFA12_STEPS=3 GFA12_WIDTH=16 bash scripts/gfa12.sh run
```

For independent validation of **all 24** generated IDs and logits against stock, launch a much more expensive matched-length run when resource conditions permit:

```bash
GFA12_FIXTURE=repeat GFA12_STEPS=24 GFA12_WIDTH=24 bash scripts/gfa12.sh run
```

This is a proposed stronger validation, **not a completed benchmark**. It may take substantially longer or hit resource guards. Do not bypass the guards to force a successful-looking result.

### 8. Configuration and reference reuse

| Variable | Default | Meaning |
|---|---|---|
| `GFA_MODEL` | `models/` or Downloads | Exact Glimmer GGUF path |
| `GFA12_FIXTURE` | `repeat` | Repeating colors; `story` is an open-ended fishing-story prompt |
| `GFA12_STEPS` | `3` | Stock decisions, 1–32 |
| `GFA12_WIDTH` | `extended` | Extended replay; `24`, `16`, `8`, or `1` run matched-length controls |
| `GFA_OLLAMA_SRC` | `vendor/ollama-gfa08` | Existing exact Ollama source checkout |
| `GFA12_ENGINE` | Pinned build under `build/gfa08/` | Existing compatible runtime build |

A completed stock reference can be reused for candidate trials. First generate the reference:

```bash
GFA12_FIXTURE=repeat GFA12_STEPS=3 bash scripts/gfa12.sh stock
```

Then substitute the actual printed run directory below:

```bash
GFA12_FIXTURE=repeat GFA12_STEPS=3 GFA12_WIDTH=extended bash scripts/gfa12.sh trial "$PWD/runs/gfa12/run.REPLACE"
```

The launcher checks fixture, model identity, reference hashes and build/source fingerprints before reuse. It rejects a changed model, mismatched setting or incomplete reference. Do not select a partial reference from an interrupted run.

### 9. Inspect and interpret the outputs

The launcher prints a unique run location under `runs/gfa12/`; reused stock runs receive a separate trial subdirectory. Keep the following artifacts locally:

| File | Purpose |
|---|---|
| `stock.txt` | Stock prompt, prefill, per-decision timings and IDs |
| `ref.f32` | Independent raw stock float32 logits for comparison |
| `trial.txt` | Candidate widths, round timings, committed decisions, acceptances, byte counts and exactness |
| `summary.txt` | Calculated rates and matched-length comparisons |
| `config`, `reference.sha256`, `source.sha256` | Reference validity and provenance |

The recorded extended output includes:

```text
w24 decisions=24 rounds=1 accepted=23 decode_us=15219770 tok_s=1.576896 stock_ids=3/3 stock_logits=606144/606144 MATCH_CHECKED
w16 decisions=16 rounds=1 accepted=15 decode_us=15237293 tok_s=1.050055 stock_ids=3/3 stock_logits=606144/606144 vs24_ids=16/16 vs24_logits=3232768/3232768 MATCH_CHECKED
w8 decisions=24 rounds=3 accepted=21 decode_us=45101411 tok_s=0.532134 stock_ids=3/3 stock_logits=606144/606144 vs24_ids=24/24 vs24_logits=4849152/4849152 MATCH_CHECKED
```

For a comparable result, inspect the actual counts, not merely process completion. A mismatch in IDs or float32 bits disqualifies the affected exactness claim. Compare throughput at the same committed length where possible, record the number of independently checked decisions, and distinguish cross-schedule agreement from independent stock agreement.

The decode timer includes Rust proposal selection, the causal target pass, greedy selection, rejected-KV trimming and endpoint checking. It excludes model loading, prefill, output checking, guards and printing. Report prefill separately. Resource guards check system swap-out growth between calls (512 MiB threshold in recorded code), reported memory headroom of at least 15%, and free disk space above 4 GiB. These are guards, not guarantees of low cumulative swap or total memory use.

The original archived logs, pilot sources, environment fingerprints and technical explanation are in [evidence/gfa12](evidence/gfa12/) and [docs/GFA12.md](docs/GFA12.md). Report new runs separately; do not overwrite archived evidence or commit large generated files.

## Glimmer research progression

GFA12 is the first experiment in this sequence to demonstrate a large single-user **full-model** gain with committed tokens. Earlier results matter because they isolated the bottlenecks that made it possible.

| Experiment | Key observation | Scope and qualification |
|---|---|---|
| [GLIMMER01/02](docs/GLIMMER02.md) | 52.7 s per additional stock token; 13.122 s sequential SSD scan | Historical one-additional-token measurement and separate I/O test |
| [GLIMMER04](docs/GLIMMER04.md) | 6.28× vs sequential, 4.968× vs tandem on terminal repeat | Eight-input real layer-zero FFN projections, not generation |
| [GFA07B](#gfa07b--reusing-glimmer-weight-blocks) | 95.62% fewer logical visits; 3.16–3.21× locked Adaptive | Synthetic slowly changing inputs, exact sampled projection scores |
| [GFA08](docs/GFA08.md) | 87.50% fewer visits vs independent packed, 0% vs Shared8 | Real captured activations favor shared traversal rather than incremental reuse |
| [GFA09](docs/GFA09.md) | 0.1567 aggregate tok/s for Shared8; 0.1624 for Packed8 | 16/16 IDs and all logits vs Packed8; failed Stock8 equality; no exact stock speedup |
| [GFA10](docs/GFA10.md) | 2.928× median resident projection; 1.012× native eight-stream gain | All 16 native IDs and 3,232,768 logits exact; native speed gate not met |
| [GFA11](docs/GFA11.md) | Exact multi-position FFN processing; 1.966× live small-model edit probe | Projection evidence on Glimmer; live generation on separate SmolLM2 only |
| **[GFA12](docs/GFA12.md)** | **1.576896 committed tok/s, 24 decisions in 15.220 s** | Full Glimmer causal inference; historical ~83.1× rate comparison, directly matched 9.44× |

### Reproduce earlier GFA experiments

GFA12 does not require the earlier activation captures. To reproduce them on the pinned model and engine instead, start with the GFA08–12 inventory and individual guides:

```bash
bash scripts/gfa-repro-check.sh
bash scripts/gfa11.sh review
bash scripts/gfa11_budget.sh
```

For fresh GFA08 capture and GFA10 compilation:

```bash
GFA_OLLAMA_SRC="$PWD/vendor/ollama-gfa08" bash scripts/gfa08.sh
bash scripts/gfa10.sh check
```

Set `GFA_CAPTURE` to the actual four-step, eight-lane capture directory printed by GFA08 for GFA11:

```bash
export GFA_CAPTURE="$PWD/runs/gfa08/capture.REPLACE"
bash scripts/gfa11.sh check
bash scripts/gfa11.sh wide
```

The default portable GFA11 path validates the original saved activation hashes. If a regenerated capture differs, `GFA11_REGENERATED=1` permits a separately identified independent capture under the validation rules in the [GFA11 run guide](docs/GFA11_RUN.md). It does not mean the captured bytes match the historical run. `GFA11_ARCHIVE=1` requires original machine-specific artifacts. SmolLM2 draft/edit probes require the separately identified pinned SmolLM2 checkpoint. See the [reproduction inventory](docs/GFA_REPRODUCIBILITY.md) for all dependencies and experiment scope.

## GFA07B · Reusing Glimmer weight blocks

**95.62% fewer logical block visits and 3.16–3.21× the packed baseline’s speed** across two runs of the locked adaptive operator. All 18,432 scores matched the packed reference bit for bit on every timed pass.

The test uses real Muse Glimmer 1.5 30B Q4_K weights and **synthetic inputs that change very little between steps**. One CPU worker processes 128 gate and 128 up rows from layer zero across eight independent input streams and nine steps, including a cold start. These figures measure projection speed and logical visits. Physical memory traffic and tokens per second remain unmeasured here.

| Operator | Logical visits | Run 1 vs packed | Run 2 vs packed |
|---|---:|---:|---:|
| Packed | 479,232 | 1.000× | 1.000× |
| Shared8 | 59,904 | 1.143× | 1.129× |
| Reuse | 479,232 | 3.602× | 3.507× |
| Combined | 20,992 | 3.568× | 3.530× |
| **Adaptive (locked)** | **20,992** | **3.209×** | **3.162×** |

GFA07B keeps the original [GFA07](docs/GFA07.md) selection fixed. Adaptive tied Combined for the fewest visits and was faster in the [original trial](evidence/gfa07b/times.tsv). Combined was faster in both repeats. Each speedup is the median of five paired timing ratios.

### Why it worked

Shared8 reads a weight block once for eight streams. Adaptive also caches each stream’s contribution across steps. Of 1,664 input blocks compared after initialization, 1,608 were unchanged, 48 needed small updates and only 8 needed rebuilding. The operator skips a weight block when every stream can reuse its result. That saved **64.96% of visits even against Shared8**.

For one to eight changed values, the kernel updates cached integer sums using the differences. It rebuilds larger changes and combines contributions in the original order. With a valid cache, Adaptive switches to Shared8 if at least 90% of stream blocks need rebuilding.

### Run GFA07B

Use an Intel Mac with AVX2 and F16C, macOS Command Line Tools and Rust 1.96.1. From a TensorTot checkout containing GFA07B, put [the Glimmer checkpoint](#reproduce-glimmer04) `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` in `models/` or `~/Downloads/`, or set `GFA_MODEL` to its absolute path.

```bash
bash scripts/gfa07b.sh
```

Look for `PASS | adaptive locked | 20992/479232 logical visits`. The printed directory under `runs/gfa07b/` contains `config.lock`, `comparison.tsv` and the full report. Timings can vary.


The GFA08 real-activation follow-up found that the synthetic slow-change assumption did not transfer: the shared traversal accounted for the useful visit reduction. GFA12 therefore prioritizes sharing across verified positions instead of assuming most real activations remain unchanged.

## TinyStories generation highlights

Measured on a 2019 13-inch Intel MacBook Pro with a Core i5-8257U, 8 GiB RAM, AVX2/FMA and Intel Iris Plus Graphics 645. These are measured results on one small model and defined prompt sets.

| Experiment | Backend | Tokens/s | Same-run speed vs Dense | Complete replies vs Dense |
|---|---|---:|---:|---:|
| [TT19 Simd](evidence/tt19/warm-rates.tsv), historical warm record | CPU | **4,128.1** | 4.75× | 128/128 across all groups |
| [TT40 Flow](evidence/tt40/summary.txt), promoted CPU schedule | CPU | **3,951.1** | **5.26×** | 48/48 |
| [TT41 Flow](evidence/tt41/summary.txt), expanded confirmation | CPU | 3,776.2 | 5.14× | 64/64 |
| [TT26 Proof24](evidence/tt26/full/summary.txt), broad verification | CPU | 3,786.0 | 5.07× | **160/160** |
| [GPU02 Metal-Q4](evidence/gpu02/summary.txt) | GPU | **421.6** | 0.56× | **16/16** |
| [GPU02 Metal-F32](evidence/gpu02/summary.txt) | GPU | 412.3 | 0.55× | 16/16 |

TT40 Flow also reached 2.22× the same-run four-worker TeamDense baseline (1,776.6 tokens/s). TT41 Field reached 3,832.3 tokens/s and 64/64 replies, but did not meet its repeatability threshold for promotion; Flow remains the preferred CPU schedule. The historical TT19 throughput is a warm timing pool, whereas TT40, TT41 and GPU02 include prompt processing. A complete match means the generated token IDs, length and stop agree with TensorTot Dense on that trial. It does not prove equality on all possible prompts or with stock llama.cpp.

### External baselines

| Engine / workload | Backend | Measured tokens/s |
|---|---|---:|
| Stock llama.cpp, tg64 (3 repeats) | Metal + BLAS | **141.47 ± 0.81** |
| Stock llama.cpp, pp128 (3 repeats) | Metal + BLAS | 1,093.55 ± 135.76 |
| Ollama 0.40.24, 64 generated tokens | 100% CPU | 1,127.0 / 1,614.4 |
| TensorTot Dense, GPU02 matched workload | CPU | 751.4 |
| TensorTot Flow, GPU02 matched workload | CPU | 3,419.0 |

**GPU02 Q4 reached 2.98× the stock llama.cpp Metal token-generation rate in a preliminary cross-workload comparison (421.6 versus 141.47 tokens/s).** The stock benchmark uses synthetic token generation, while GPU02 times independent complete replies including prompt processing and readback. The stock table reports MTL,BLAS and the run requested 99 GPU layers. Per-layer assignment and token agreement with stock have not yet been established. A matched-workload stock speedup remains to be measured. Ollama's runner reported no usable GPU; its measurements are CPU generation-only and cannot establish a GPU baseline.

[Stock benchmark setup and evidence](evidence/stock-metal/README.md) · [GPU02 measured result](evidence/gpu02/summary.txt)

### Research records for approximate drafts

TT24 Wave Route reached **6,292,596 draft tokens/s** (9,977.02× its original Dense rate), and TT25's high-range frontier reached 6,222,662 draft tokens/s (10,140.38×). Both produced 0/15 complete replies. These rates describe autonomous candidate prediction. They must be reported separately from committed model inference. Browse the [saved model recipes](research-models/README.md) and [historical results and reproduction commands](docs/EXPERIMENT_HISTORY.md).

## Historical GLIMMER04 — streamed Q4_K operator research

GLIMMER04 transfers TT40's AVX2 quantized arithmetic, GPU09/GPU10's shared
weight-load scheduling and GLIMMER03's bounded read-ahead to the official
Muse Glimmer 1.5 30B INT4 Q4_K checkpoint (15,686,273,440 bytes, about
14.61 GiB). It executes real layer-zero FFN gate, up and down
matrix-vector projections on eight deterministic signed-byte input vectors.
The checkpoint remains packed on SSD and unchanged. Four CPU workers
consume row-aligned tiles; two staging buffers use at most 32 MiB combined.

**Recorded terminal-repeat results: 6.28× versus sequential single-input processing and
4.968× versus the same tandem single-input schedule.** These are operator
throughput ratios over equal projection work, not generated tokens/s.
This earlier operator experiment did not establish a Glimmer generation or quality claim.

| Repeat | Sequential (8 traversals) | Tandem single | Shared 2 | Shared 4 | Shared 8 | Shared 8 vs tandem |
|---|---:|---:|---:|---:|---:|---:|
| [Initial](evidence/glimmer04/micro.oraAQZ.txt) | 0.688 s | 0.588 s | 0.289 s | 0.162 s | 0.138 s | 4.263× |
| [Confirmation](evidence/glimmer04/micro.SqbAAs.txt) | 0.795 s | 0.634 s | 0.307 s | 0.164 s | 0.155 s | 4.077× |
| [Terminal repeat](evidence/glimmer04/micro.bf1BnE.txt) | 0.936 s | 0.740 s | 0.373 s | 0.190 s | 0.149 s | 4.968× |

Across the three runs, pooled elapsed times imply approximately 5.47× vs
sequential and 4.44× vs tandem single (based on rounded report times).
Requested packed weight bytes per eight outputs fall from 1,794,244,608
to 224,280,576 (87.5% less). Each run checks 372,736 scores against four
alternative schedules bitwise, plus 72 sampled scalar reference scores.
All three recorded zero **additional system swap-outs**; that does not
mean the machine had no existing swap usage. F_NOCACHE is requested,
but the application byte counts do not measure physical SSD traffic.

### Reproduce GLIMMER04

Use an Intel x86_64 Mac with AVX2 and F16C, Rust (tested with 1.96.1), Bash,
macOS Command Line Tools and enough disk space for the checkpoint.
The test host is a **2019 13-inch MacBook Pro, Core i5-8257U, 8 GiB RAM,
Intel Iris Plus Graphics 645 and internal SSD**. The integrated GPU is
not used by GLIMMER04. Apple Silicon, Windows and Linux are not supported
by this experiment yet. No Ollama, GPU runtime, Cargo downloads, Python,
TinyStories weights or full-model memory residency are needed.

Clone the repository revision that includes GLIMMER04:

```bash
git clone https://github.com/Y3LLOWVESTS/tensortot.git
cd tensortot
test -f scripts/glimmer04.sh
```

Obtain only `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from the
[official Meta GGUF repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF),
following any model access and licensing requirements. The vision projector
and DFlash2 draft checkpoint are not needed. Put it in the repository's
ignored `models/` directory or leave an existing copy in Downloads.

For a fresh download, the optional helper uses the Hugging Face CLI (`hf`,
installed and authenticated separately if access requires it):

```bash
bash scripts/glimmer-model.sh download
```

For an existing checkpoint, set its absolute path and verify it:

```bash
export GLIMMER_GGUF="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
bash scripts/glimmer-model.sh check
```

The helper checks the exact local checkpoint checksum (SHA-256
`ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`). The benchmark
does not re-hash all 15.7 GB on each run; verify once before the first run.

```bash
bash scripts/glimmer02.sh inventory
bash scripts/glimmer04.sh micro
```

GLIMMER04 regenerates the tensor inventory itself, builds with rustc, and
writes its report to a new ignored `runs/glimmer04/micro.*` directory.
Inspect the verification and system swap-out lines. If the model is
downloaded to `models/`, the scripts find it automatically. The
optional `full` mode tests all 156 FFN matrices and requests roughly
268 GB of reads; the three-matrix micro run reproduces the published
results. Full mode has not been qualified.

GLIMMER02 inventories the 52-layer checkpoint and measures bounded SSD
read throughput; GLIMMER03 is a historical byte-processing proxy; GLIMMER04
performs actual packed projections, not causal inference. GFA12 subsequently brought those streaming and shared-weight principles into full single-sequence target generation. See the flagship section for measured throughput and the remaining validation gates.

[GLIMMER02 notes](docs/GLIMMER02.md) · [GLIMMER04 implementation and evidence](docs/GLIMMER04.md)

## Reproduce TinyStories CPU and GPU experiments

Current full generation adapters are tested on Intel x86_64 macOS with AVX2 and FMA (Rust 1.96.1). Native Metal requires a working macOS Metal device. Apple Silicon support and full portable GPU generation are planned work. GPU01's portable operator can also be compiled on compatible Windows/Linux systems.

Requirements:

- Git, Bash, Rust and Cargo; macOS Command Line Tools for the Intel CPU and native Metal experiments. Install with `xcode-select --install` if missing.
- `curl` and `shasum` for obtaining and verifying the model. No Python, CUDA, Ollama server, K8DNZ checkout or prior run data is required for the main TensorTot benchmarks.
- GPU01 and GPU02 fetch their locked Rust dependencies on the first build. GPU01 can use Metal, Vulkan or DX12 through wgpu, depending on available hardware and drivers. CPU experiments use rustc and the standard library.
- CMake and a C++ compiler are needed only for the optional external llama.cpp reference build. On Intel macOS, package managers may compile CMake from source; a compatible prebuilt CMake distribution is an alternative.

### Obtain the exact model

```bash
git clone https://github.com/Y3LLOWVESTS/tensortot.git
cd tensortot
mkdir -p models
test -f models/stories15M-q4_0.gguf || curl --fail --location --output models/stories15M-q4_0.gguf 'https://huggingface.co/ggml-org/models-moved/resolve/aa8fd9b9b46c50f05dd4eac3ba4ea456e5cdafaa/tinyllamas/stories15M-q4_0.gguf'
export TINY_GGUF="$PWD/models/stories15M-q4_0.gguf"
printf '%s  %s\n' 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 "$TINY_GGUF" | shasum -a 256 -c -
```

If you already have the file, set `TINY_GGUF` to its absolute path. Check the digest before running. The nominal 15M model reports 24.41M parameters and 17.50 MiB in the stock benchmark. The checkpoint is supplied separately; different quantizations are unsupported by these pinned experiments.

### Select a backend

Run from the repository root. The selector invokes the existing research harnesses and builds the selected implementation as needed. It does not install a system service.

| Mode | Command | What it runs |
|---|---|---|
| CPU | `bash scripts/tensortot.sh cpu` | TT40 Flow with Three and Relay controls; 24 prompts, two passes |
| CPU expanded | `bash scripts/tensortot.sh cpu-expanded` | TT41 Flow, Ring and Field; 32 prompts, two passes |
| Apple GPU | `bash scripts/tensortot.sh metal` | GPU02 full Metal decoder vs CPU controls; 8 prompts, two passes |
| Apple GPU expanded | `bash scripts/tensortot.sh metal full` | Same comparison over all 32 TT41 starts |
| Portable GPU | `bash scripts/tensortot.sh wgpu` | GPU01 layer-zero FFN operator experiment (Intel Mac capture) |
| List GPU devices | `bash scripts/tensortot.sh devices` | GPU01 adapter discovery |

The direct commands remain available.

```bash
bash scripts/tt40.sh micro
bash scripts/tt41.sh micro
bash scripts/gpu02.sh micro
```

The first TT40, TT41 or GPU02 run automatically prepares a local TT21 teacher cache when absent, verifies the pinned input hashes and compiles the engine. If you encounter a cache error, run `bash scripts/tt21-prepare.sh` with the pinned model. Teacher data is used for preparation/audit; the timed generation independently evolves its own token history.

For an operator comparison only:

```bash
bash scripts/gpu01.sh cpu
bash scripts/gpu01.sh metal
bash scripts/gpu01.sh wgpu
```

GPU01 uses a shared input contract for native Metal and wgpu/WGSL. The portable backend can capture and execute locally on this Intel Mac; Windows/Linux currently require a compatible fixture captured on the supported Intel Mac and transferred locally. See [GPU01 documentation](gpu/README.md) for standalone build, fixture handling and adapter selection (`TT_API`, `TT_ADAPTER`). GPU02 is the full Metal generation path; full Vulkan/DX12 generation and NVIDIA validation remain future work. There is no CUDA dependency.

### Verify a clean checkout and inspect results

```bash
bash scripts/verify-experiments.sh
bash scripts/tt40.sh check
bash scripts/tt41.sh check
```

The first command checks tracked experiment sources and archived inputs against HEAD and verifies their checksums. The CPU checks exercise small synthetic invariants. The model runs write unique directories under `runs/tt40/`, `runs/tt41/`, `runs/gpu01/` and `runs/gpu02/`. Keep the summary, build metadata and result hashes for comparisons. GPU02's `replies.tsv` records the independent generated IDs and the first divergence, if any; its summary reports complete reply agreement and attention-cache differences. A successful process exit means the trial completed. Inspect the printed verdict to establish speed and agreement.

Source files, shader code, Cargo lockfiles, scripts, pinned input manifests and the archived benchmark summaries belong in Git. The original model, generated teacher data, compiled executables, fixtures and local reply histories stay in ignored directories. No installer from an external workspace is needed on a complete checkout.

## GPU architecture and research roadmap

GPU02 implements a complete six-layer autoregressive decoder on Metal. Its FP32 and Q4 layouts share the original weights and full causal KV state. Cooperative workgroups calculate the projections, the output head scores 15,072 unique rows and eight dependent positions share a command buffer. The next selected token remains available on the device, and no CPU fallback or teacher token injection is credited. Both layouts matched 16/16 complete replies over 896 emitted IDs. The maximum absolute observed KV difference from Dense was 5.722e-6; bitwise floating-point equality has not been established.

| GPU02 Q4 timing | Time |
|---|---:|
| Total wall time per emitted token | 2,371.69 µs |
| Device time per emitted token | 1,965.96 µs |
| Host encoding per emitted token | 298.61 µs |
| Diagnostic body per replayed position | 1,747.0 µs |
| Diagnostic head per replayed position | 410.4 µs |

Device and encoding times are parts of wall time. The body/head timings are from a separate diagnostic replay. GPU02 remains about 8.1× slower than its same-run CPU Flow baseline. The Iris device reports SIMD-group reduction support, but no SIMD-group matrix multiplication or tensor support. That makes both GPU scheduling and arithmetic efficiency central to the next iteration.

1. Establish a matching stock llama.cpp comparison on the same prompts, token limits, greedy selection and timing boundaries, including verified backend placement.
2. Improve native Metal first: fuse dependent operations where correctness permits, tune row tiling and parallel reductions for the actual device, keep packed weights and state resident, and reduce command overhead. Evaluate body and head costs independently before retuning the whole decoder.
3. Preserve the existing CPU Flow implementation as the portable reference for correctness on the supported host. Keep experimental GPU changes isolated and promote a new route only after repeatable gains with complete replies and bounded cache error.
4. Expand the wgpu path to resident attention, layer state and generation; support Vulkan/DX12 on non-Apple systems, including compatible NVIDIA hardware without requiring CUDA. Test each device separately, then expand native Apple Silicon support.
5. Extend qualification to longer contexts, unseen prompts and larger GGUF checkpoints. The earlier CPU targets and the new 10× Flow GPU target remain research objectives; no such matching GPU result has been demonstrated.

See [TT40](native/tt40/README.md), [TT41](native/tt41/README.md), [GPU01](gpu/README.md) and [GPU02](gpu02/README.md) for implementation details and evaluation gates.

## Research priorities

The immediate task is to turn the favorable GFA12 result into a broader, defensible single-user inference improvement. Keep the GFA12 implementation and archived results intact as the control.

1. **Strengthen independent validation.** Complete 24-vs-24 stock and streamed comparisons where the memory guards permit. Repeat with mirrored ordering and stable hardware conditions. Record actual complete output IDs, raw logit comparisons, prefill, decode and time to first output group.
2. **Measure real workloads.** Evaluate the supplied story fixture first, then unseen short and longer prompts, not just periodic text. Report acceptance, rejected positions, committed tokens per traversal and throughput. Explicitly test correction and causal KV rollback on Glimmer.
3. **Improve the proposer.** Explore K8DNZ-inspired deterministic integer field/trajectory candidates and other compact prefix-derived predictors against the current suffix control. Do not give a predictor access to future target tokens. Retain only changes that improve independently verified throughput net of their overhead.
4. **Reduce the cost of a failed or absent proposal.** Continue bounded read-ahead, cache budgeting, exact packed kernels and scheduling. Measure bytes per committed token and full wall latency, not only logical visit reductions.
5. **Extend portability and sampling.** Establish exactness on each new backend and checkpoint; qualify larger contexts, non-greedy verification, Apple Silicon, Linux and portable GPU execution separately.

## Research archive

- [GFA01 gradient-field screen](docs/GFA01.md) — all six alternatives reverted to the original Q4_K blocks on the sampled layer-zero up projection.
- [GFA08–12 source and evidence inventory](docs/GFA_REPRODUCIBILITY.md) — integrated native experiments and archival checks.
- [GFA12 technical report](docs/GFA12.md) — single-sequence benchmark, measured limits and complete reproduction configuration.
- [Historical CPU results, saved recipes and reproduction guide](docs/EXPERIMENT_HISTORY.md) — TT01–TT26, including the high-throughput draft frontier and complete-match controls.
- [Frozen candidate registry](research-models/README.md) — individually runnable field recipes and evidence.
- [Original TensorTot build plan](tensortot_Build_Plan.md) and [observer pilot](evidence/pilot.txt) — K8DNZ-inspired research foundations.

## Evidence and contribution principles

Commit reproducible source, shader code, lockfiles, scripts, model identities, concise benchmark summaries and archived verification manifests. Keep checkpoints, generated teacher caches, build products, raw activations, large score buffers and local run directories out of Git. Model downloads are separate and governed by their original licenses.

Always distinguish synthetic operator throughput, projected rates, autonomous proposal throughput, target-committed token throughput, equal-work comparisons and historical cross-workload ratios. A result earns promotion through measured end-to-end work and the declared correctness gates, not an extrapolation from a fast kernel.

TensorTot remains an experimental inference research codebase, not a production serving system or a universal acceleration guarantee. The flagship is a demonstrated outcome on one modest machine under a precisely defined, favorable workload — and a starting point for broader verified acceleration.
