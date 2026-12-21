# TensorTot

TensorTot is an experimental Rust engine for single-sequence CPU generation. We use a frozen TinyStories 15M checkpoint and compare every reply with TensorTot’s original Dense decoder. The fixed-point K8DNZ observer supplies paired features for some of the predictors.

## Preliminary results on a 2019 Intel MacBook Pro

### TT26 direct checks of two frozen drafts

On [160 prompts](../evidence/tt26/full/summary.txt), the TT24 and TT25 drafts ran at 826.95× and 617.41× Dense with 0 complete matches each. With six-layer verification, **Proof24 matched 160/160 at 3,786.0 tokens/s (5.07×)** and **Proof25 matched 160/160 at 3,780.8 tokens/s (5.06×)**. The same-run Simd control reached 5.04×. The 400× target remains open. [Working principles and reproduction](../native/tt26/README.md) · [Raw token IDs](../evidence/tt26/full/replies.tsv)

### Saved high-throughput draft model recipes

**TT24 Wave Route emitted 6,292,596 draft tokens/s at 9,977.02× its original Dense baseline (630.71 tokens/s).** TT25's completed high-range frontier recorded a 6,222,662 draft tokens/s configuration at 10,140.38× its independently measured Dense baseline (613.65 tokens/s). These are autonomous **approximate candidate generators**, not faithful LLM inference throughput. Both reproduced **0/15 complete replies**. The highest fixed-history agreement found in the completed local TT25 frontier was 587/1,264 (46.44%).

The following are individually frozen, runnable model recipes. Each name links to its configuration, measured baseline, results and source evidence. Prediction coverage and accuracy come from a separate Dense-history audit, not from parallel generation or supplying gold tokens to the decoder.

| Saved draft recipe | Draft tokens/s | Dense tokens/s | vs Dense | Next-token hits | Candidate coverage | Complete replies |
|---|---:|---:|---:|---:|---:|---:|
| [tt24-wave-route-record](../research-models/profiles/tt24-wave-route-record.tsv) | 6292596 | 630.71 | 9977.02× | 476/1264 (37.66%) | 761/1264 (60.21%) | 0/15 |
| [tt24-suffix-blend-wide](../research-models/profiles/tt24-suffix-blend-wide.tsv) | 608127 | 749.57 | 811.30× | 561/1264 (44.38%) | 1187/1264 (93.91%) | 0/15 |
| [tt24-context-blend-wide](../research-models/profiles/tt24-context-blend-wide.tsv) | 471261 | 749.57 | 628.71× | 532/1264 (42.09%) | 1192/1264 (94.30%) | 0/15 |
| [tt25-suffix-gradient](../research-models/profiles/tt25-suffix-gradient.tsv) | 2048859 | 751.80 | 2725.25× | 581/1264 (45.97%) | 914/1264 (72.31%) | 0/15 |
| [tt25-suffix-phase](../research-models/profiles/tt25-suffix-phase.tsv) | 2136082 | 751.80 | 2841.27× | 579/1264 (45.81%) | 933/1264 (73.81%) | 0/15 |
| [tt25-weight-context](../research-models/profiles/tt25-weight-context.tsv) | 585271 | 751.80 | 778.49× | 578/1264 (45.73%) | 1171/1264 (92.64%) | 0/15 |
| [tt25-wide-residual](../research-models/profiles/tt25-wide-residual.tsv) | 660995 | 751.80 | 879.21× | 578/1264 (45.73%) | 1164/1264 (92.09%) | 0/15 |
| [tt25-suffix-wide](../research-models/profiles/tt25-suffix-wide.tsv) | 804846 | 751.80 | 1070.55× | 573/1264 (45.33%) | 1187/1264 (93.91%) | 0/15 |
| [tt25-wave-route-record](../research-models/profiles/tt25-wave-route-record.tsv) | 6222662 | 613.65 | 10140.38× | 472/1264 (37.34%) | 764/1264 (60.44%) | 0/15 |
| [tt25-frontier-gradient-wide](../research-models/profiles/tt25-frontier-gradient-wide.tsv) | 404965 | 613.65 | 659.93× | 587/1264 (46.44%) | 1177/1264 (93.12%) | 0/15 |
| [tt25-frontier-gradient-16](../research-models/profiles/tt25-frontier-gradient-16.tsv) | 638950 | 613.65 | 1041.23× | 587/1264 (46.44%) | 1107/1264 (87.58%) | 0/15 |
| [tt25-frontier-coverage](../research-models/profiles/tt25-frontier-coverage.tsv) | 396683 | 613.65 | 646.43× | 522/1264 (41.30%) | 1194/1264 (94.46%) | 0/15 |

The [saved model registry](../research-models/README.md) preserves 3,238 high-range measurements, including 486 TT24, 424 TT25 pilot and 2,328 completed local TT25 frontier records. Some recipes were measured more than once. The local run finished 2,572 trials; its 244 sub-floor rejections remain in the archived ledger, not the high-range registry. The results reflect the baseline and system load of each run and must not be pooled as a single speed comparison.

Run a frozen model directly without starting the search engine:

```bash
bash scripts/tt-models.sh list
bash scripts/tt-models.sh run tt24-wave-route-record
bash scripts/tt-models.sh run tt25-suffix-gradient
bash scripts/tt-models.sh export frontier-v1
```

The last command saves individual recipe files for all archived records and any available retained 600×+ records from the local TT25 session. The original checkpoint and frozen teacher cache are required; separate model weights are not bundled. Full independent evaluation is available by adding `full` to a run command. See [model reproduction and definitions](../research-models/README.md).

### Faithful models and earlier experiments


**[TT20D](../native/tt20d/README.md) matched 144/144 replies at 3,605 tokens/s with Simd across all groups, 4.99× Dense and 2.14× TeamDense.** Recall generated 521,022 draft tokens/s on the same pooled workload and diverged by the eighth token on every prompt. The experiment excluded training histories beginning with any evaluation prompt.

**TT18 Echo produced 420,700 draft tokens/s at 613× Dense. It reproduced 0 of 114 replies.** In the same experiment, Simd produced 2,926 tokens/s at 4.26× Dense with 114/114 replies identical.

**TT19 Simd reached 4,128 tokens/s at 4.75× Dense and matched 128/128 replies.** The fastest TT19 warm draft reached 674,266 tokens/s. None of the fast drafts reproduced a complete reply. The 600× target with complete agreement remains open.

| Run and decoder | Warm tokens/s | vs Dense | vs TeamDense | Complete replies across all groups |
|---|---:|---:|---:|---:|
| TT18 Dense | 686.13 | 1.00× | 0.47× | 114/114 |
| TT18 TeamDense | 1,469.73 | 2.14× | 1.00× | 114/114 |
| TT18 Simd | 2,925.87 | 4.26× | 1.99× | 114/114 |
| TT18 Orbit draft | 407,180.70 | 593.44× | 277.04× | 0/114 |
| TT18 Echo draft | 420,700.20 | 613.15× | 286.24× | 0/114 |
| TT19 Dense | 869.33 | 1.00× | 0.44× | 128/128 |
| TT19 TeamDense | 1,964.71 | 2.26× | 1.00× | 128/128 |
| **TT19 Simd** | **4,128.06** | **4.75×** | **2.10×** | **128/128** |
| TT19 SelectPair | 3,898.13 | 4.48× | 1.98× | 128/128 |
| TT19 Compact draft | 674,265.91 | 775.61× | 343.19× | 0/128 |
| TT19 Prune draft | 639,352.39 | 735.45× | 325.42× | 0/128 |
| TT20D Dense | 862.32 | 1.00× | 0.45× | 144/144 |
| TT20D TeamDense | 1,899.18 | 2.20× | 1.00× | 144/144 |
| TT20D Simd | 3,331.69 | 3.86× | 1.75× | 144/144 |
| TT20D Recall draft | 489,539.75 | 567.70× | 257.76× | 0/144 |
| TT20D Proof | 3,982.42 | 4.62× | 2.10× | 144/144 |

Throughput here pools two warm rotations on 18 starts. The agreement column counts distinct replies over every group, including prompts timed with empty caches. Each ratio uses that run’s baseline. These numbers describe TensorTot’s CPU adapter. Stock Ollama, llama.cpp and larger checkpoints require separate comparisons. Across all 128 TT19 prompts counted once, including cold prompt work, Simd delivered 3,561.80 tokens/s against Dense at 729.02 and TeamDense at 1,736.35.

Echo generates one token at a time from the prompt and its own outputs. It avoids the six-layer transformer body by adding precomputed scores and sometimes copying a previous continuation. In a separate audit with Dense history provided at each decision, Echo chose the Dense token **958/2,304 times (41.58%)**. That measures next-token agreement with a particular decoder. A single disagreement fails a whole reply. The audit does not supply tokens to a timed decoder.

See the [TT18 timings](../evidence/tt18/warm-rates.tsv), [TT18 audit](../evidence/tt18/audit.tsv), [TT19 timings](../evidence/tt19/warm-rates.tsv), [TT19 report](../native/tt19/README.md) and [per-prompt diagnosis](../evidence/tt19/diagnosis.tsv).

## Reproduce the experiments

### Inspect the saved measurements

Use a checkout containing the saved model catalog. Confirm the revision includes `scripts/tt-models.sh` before running the latest experiments. Run the following from a new parent directory if cloning. Researchers with an existing checkout can start at the first Bash command from its root.

```bash
git clone https://github.com/Y3LLOWVESTS/tensortot.git
cd tensortot
bash scripts/verify-experiments.sh
bash scripts/tt18.sh review
bash scripts/tt19-report.sh
bash scripts/tt20d-report.sh
```

The repository check exports HEAD into a temporary directory, compares source paths and contents with the local checkout, and checks the experiment entry points and pinned dependencies. It detects uncommitted source. The report recomputes throughput and agreement from the saved tables. Neither step runs the model. The portable source export omits documentation, evidence, checksums and TSV inputs by design. Use Git for reproduction.

### Requirements for TT18 through TT25 and saved model recipes

- An Intel Mac running x86_64 macOS with AVX2 and FMA. The archived TT19 build used macOS 15.7.7, Rust 1.96.1 and four CPU threads where supported. The runner checks the target features. A native Apple Silicon build is outside this benchmark.
- Bash, Git, the macOS command line tools, `rustc`, `shasum`, `awk`, `tar` and `curl` for download. Use `xcode-select --install` if the command line tools are missing. Install Rust with rustup if necessary. No GPU, running server, Ollama or separate K8DNZ checkout is needed for these runs.
- The original `stories15M-q4_0.gguf`. The runner checks SHA-256 before compilation. Requantized files with the same name will fail.

```bash
uname -sm
rustc -Vv
rustc -C target-cpu=native --print cfg | grep -E 'avx2|fma'
mkdir -p models
test -f models/stories15M-q4_0.gguf || curl --fail --location --output models/stories15M-q4_0.gguf 'https://huggingface.co/ggml-org/models-moved/resolve/aa8fd9b9b46c50f05dd4eac3ba4ea456e5cdafaa/tinyllamas/stories15M-q4_0.gguf'
export TINY_GGUF="$PWD/models/stories15M-q4_0.gguf"
printf '%s  %s\n' 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 "$TINY_GGUF" | shasum -a 256 -c -
```

If the model is already available, skip the download and point `TINY_GGUF` at its absolute path. When the variable is unset, the runner checks `models/` and then `$HOME/Downloads/`. A failed digest check means the file needs to be replaced with the pinned checkpoint.

### TT23 · Automated feed-forward search

[TT23](../native/tt23/README.md) explores seven families of FFN replacements using
separate training and reconstruction-screen trajectories. It searches 36
diagnostic candidates and a finite grid of 14,505 configurations. Finished
candidates are checkpointed, the search can resume under a time budget, and
held-out generation is reserved for a single promoted winner. In the initial
85-candidate [pilot](../evidence/tt23/results.tsv), one adaptive precision
candidate matched all seven historical stress replies at 3,804 tokens/s
(5.06× Dense, 1.04× Fine in that run). The gain is provisional and the fresh
holdout remains unused. No 10× or 600× faithful result has been established.

```bash
bash scripts/tt23.sh fast search-v1
caffeinate -i bash scripts/tt23.sh exhaustive search-v1 28800
bash scripts/tt23.sh report search-v1
bash scripts/tt23.sh validate search-v1
```

### TT22 · Paired fields and six-layer timing

[TT22](../native/tt22/README.md) screens the feed-forward and attention calculations on small prompt sets. On 39 distinct starts Fine matched all 39 at 3,545 tokens/s, 5.00× Dense and 2.32× TeamDense. Spin produced 4,100 tokens/s with 35 matches. The timing pool includes development prompts and seven historical precision failures. The speed gain in Fine came from the attention implementation. The evolving field that replaced feed-forward projections missed all eight development replies.

```bash
bash scripts/tt22-report.sh pooled
bash scripts/tt22.sh stress
bash scripts/tt22-verify.sh latest stress
```

### TT21 focused context experiments

[TT21](../native/tt21/README.md) compares suffix memory, paired recurrent updates and subject-conditioned ranking. On eight fresh 48-token prompts, retaining older context improved Gate from 175 to 189 of 384 next-token decisions. The combined Route predictor reached 193/384 and 0/8 complete replies. [TT21B](../native/tt21b/README.md) recovered all 19 short replies using the six-layer state and a 3,872-row output bank. It measured 3,401 tokens/s at 4.72× Dense on that small screen.

To check stored evidence and reproduce the focused experiments use the following commands. The first generation run prepares a local teacher cache once.

```bash
bash scripts/tt21-verify.sh
bash scripts/tt21.sh small
bash scripts/tt21.sh confirm
bash scripts/tt21b.sh
bash scripts/tt21-verify.sh latest
```

### Trace one error, then reproduce the strict TT20D run

```bash
bash scripts/tt20.sh probe
cat "$(cat runs/tt20/latest)/probe.tsv"
bash scripts/tt20d.sh check
bash scripts/tt20d.sh full
bash scripts/tt20d-report.sh latest
```

The probe isolates 24 decisions without fitting a teacher. TT20D runs independently of previous outputs. The full run includes 144 prompts, at least one timed pass per group, fixed-history audits and a comparison against Dense. Use the following sequence only to reproduce the intervening experiments.

```bash
bash scripts/tt20.sh micro
bash scripts/tt20.sh full
bash scripts/tt20-report.sh latest
bash scripts/tt20b.sh full
bash scripts/tt20b-report.sh latest
bash scripts/tt20c.sh
bash scripts/tt20c-report.sh latest
```

[TT20](../native/tt20/README.md) tests paired query and key terms, shifted controls and several repairs. [TT20B](../native/tt20b/README.md) studies vocabulary omissions. [TT20C](../native/tt20c/README.md) found one prompt embedded in a teacher continuation and separates missing from misranked tokens. [TT20D](../native/tt20d/README.md) retrains with a prefix cutoff. Its [first-error data](../evidence/tt20d/first.tsv) explain why the high-rate drafts still fail. To review without running inference, omit `latest` from any report command.

### Run TT19

```bash
bash scripts/tt19.sh check
bash scripts/tt19.sh full
bash scripts/tt19-report.sh latest
run="$(cat runs/tt19/latest)"
cat "$run/warm-rates.tsv" "$run/extra-rates.tsv"
```

Use `bash scripts/tt19.sh screen` for the short warm experiment. Only a standard `full` run produces all groups required by the latest report. The full run compiles once and fits the frozen tables before timing. Run on an idle machine. CPU load, frequency and temperature affect timings. Keep `build.txt` and `results.sha256` with the output.

### Reproduce the original 420,700 result

```bash
bash scripts/tt18-verify.sh
bash scripts/tt18.sh check
bash scripts/tt18.sh full
bash scripts/tt18-verify.sh latest
run="$(cat runs/tt18/latest)"
cat "$run/warm-rates.tsv" "$run/audit.tsv"
```

The saved verifiers check source and result hashes. The latest verifiers also compare generated ID files against archived hashes. Only the local runs contain the new raw histories. Expected agreement applies to the specified model, implementation and prompts. It does not prove equivalence for all inputs.

## Early measurements

| Experiment | Measured improvement | Output fidelity |
|---|---:|---|
| TT01 · Vocabulary projection reuse | **1.20×** decoding throughput | Identical token IDs |
| TT05 · Selective feed-forward computation | **4.52×** isolated operator speed | Approximate layer updates |
| TT05 · Live field-assisted generation | **1.45×** decoding throughput | 0/6 identical replies |
| TT05 · Verified speculative generation | **0.26×** dense throughput | 6/6 identical replies |

TT01 demonstrated that structural reuse can accelerate real generation while preserving the reference output. TT05 demonstrated a substantial reduction in feed-forward computation, followed by a smaller improvement in live decoding speed. Its approximate predictor still changes too many token decisions. Dense verification restores the reference replies, but currently costs more time than it saves.

The 10× exact-generation objective remains open. All results are measured against the corresponding baseline in the same experiment.

## Research approach

Transformer inference repeatedly reads large weight matrices and performs expensive numerical operations. tensortot explores whether mathematical structure can reduce this work, particularly on CPUs with limited memory bandwidth.

- **Structural reuse** — identify repeated weight rows and reuse their computed scores while preserving vocabulary IDs.
- **Deterministic fields** — derive features from the K8DNZ mechanism using integer turns, paired positions and modular arithmetic.
- **Selective evaluation** — predict a feed-forward update and recompute only the channels expected to contribute the most useful corrections.
- **Speculative decoding** — propose several tokens with a cheaper predictor and verify their decisions against the original model.
- **Reproducible measurement** — compare operator latency, complete decoding throughput, token agreement and verification costs using frozen checkpoints and reference fixtures.

The K8DNZ observer operates deterministically with fixed-point arithmetic. Model fitting and numerical inference are isolated in the Rust adapters.

## TT05 — Live field-assisted inference

TT05 integrates the experimental predictor into all six transformer layers of the TinyStories decoder. A separate verification mode uses the same predictor to draft up to four tokens before checking them with the dense model.

### Isolated feed-forward performance

| Measurement | Dense FFN | Field predictor + two corrections |
|---|---:|---:|
| Initial run | 79.42 µs | 17.79 µs |
| Clean checkout | 80.47 µs | 17.80 µs |
| Clean checkout speedup | 1.00× | **4.52×** |

Each layer's dense feed-forward network evaluates 768 channels using three weight matrices. The two-group configuration directly evaluates 64 of those channels and predicts the remaining contribution. This reduces the direct dense weight-product count from 663,552 to 55,296 per layer, with additional work for prediction and routing. Attention and vocabulary projection still execute during generation.

### End-to-end decoding

Measured in committed output tokens per second.

| Run | Dense | Field predictor | Verified drafts |
|---|---:|---:|---:|
| [Initial](../evidence/tt05/first/summary.txt) | 913.1 | 1,241.1 (**1.36×**) | 221.6 (0.24×) |
| [Clean checkout](../evidence/tt05/summary.txt) | 879.0 | 1,278.4 (**1.45×**) | 225.8 (0.26×) |
| Local repeat | 829.8 | 1,153.0 (**1.39×**) | 183.5 (0.22×) |

The repository includes the underlying measurement tables for the initial and clean-checkout runs. The additional local repeat provides timing context. All three runs yielded the same agreement counts.

### Full clean-checkout results

| Mode | Configuration | Tokens/s | Same-prefix agreement | Identical replies |
|---|---|---:|---:|---:|
| `dense` | Full reference decoder | 879.0 | 192/192 | 6/6 |
| `mapped0` | Prediction only | 1,594.8 | 25/192 | 0/6 |
| `mapped2` | Two corrected groups per layer | 1,278.4 | 38/192 | 0/6 |
| `mapped6` | Six corrected groups per layer | 960.6 | 50/192 | 0/6 |
| `middle2` | Two corrected groups in layers 1–4 | 1,119.6 | 65/192 | 0/6 |
| `last2` | Two corrected groups in the final layer | 944.7 | 131/192 | 0/6 |
| `orbit2` | Regular wave features | 1,286.7 | 18/192 | 0/6 |
| `shuffle2` | Shuffled wave features | 1,229.9 | 19/192 | 0/6 |
| `signed2` | Sign-only mapping | 1,314.3 | 36/192 | 0/6 |
| `pca2` | Principal-direction control | 1,292.1 | 38/192 | 0/6 |
| `verified4` | Dense verification of four-token drafts | 225.8 | — | 6/6 |

Same-prefix agreement measures next-token choices against a fixed reference history. Identical replies require every generated token ID and the reply length to agree during live generation.

The verified configuration accepted **114 of 1,797 draft proposals (6.34%)**. Increasing draft accuracy is essential before speculative decoding can become competitive. The principal-direction control matched the mapped field's next-token agreement, so a distinct advantage from the frustum geometry remains unproven.

## How the field predictor works

The predictor starts with the input to a transformer feed-forward network (FFN). The original computation is

```math
z = \operatorname{SiLU}(Gx) \odot Ux, \qquad y = Dz
```

Here, `G` and `U` are the gate and up projections, and `D` is the down projection.

1. **Generate features.** Take paired wave samples inspired by the K8DNZ frustum, with positions separated by half a turn. Map these samples into a 16-feature representation of the layer input.
2. **Predict the update.** Fit a separate ridge model for each layer using 384 dense calibration states. Precompute the down-projected prediction so the approximate update can be evaluated cheaply.
3. **Apply selective corrections.** Divide the 768 channels into 24 groups of 32. Rank their predicted error reduction, evaluate the selected groups using the original weights, and add the difference between their actual and predicted contributions.
4. **Verify generated tokens.** In speculative mode, accept the prefix of the draft that agrees with the dense greedy decoder, commit its first correction when needed, and rewind the speculative caches.

In TT05, all original weights remain resident. The five fitted variants and shared expanded columns add roughly 8.1 MB of array storage across six layers. The experiment explores computation reduction and makes no claim of GGUF compression.

See [TT05 methodology](../docs/TT05.md) for the equations, calibration procedure, controls and verification details.

## Reproduce TT05

### Requirements

- Intel Mac (x86-64) with AVX2
- macOS Command Line Tools
- Bash and Rust (tested with rustc 1.96.1)
- The exact `stories15M-q4_0.gguf` model for inference experiments

TT05 runs locally and offline using the Rust standard library and macOS system libraries. It requires no Ollama service, Python, external K8DNZ checkout or previous benchmark runs. Model weights are supplied by the user and are excluded from the repository.

### Inspect the TT05 recording

```bash
bash scripts/tt05.sh review
```

The review command works without model weights. It prints the latest successful local summary or the bundled measurement on a fresh checkout.

### Run the TT05 benchmark

Place the required model in `models/stories15M-q4_0.gguf` or in your Downloads directory. Alternatively, set its absolute path explicitly.

```bash
export TINY_GGUF="$HOME/Downloads/stories15M-q4_0.gguf"
bash scripts/tt05.sh check
bash scripts/tt05.sh
```

If the file is in `models/`, omit the export line so the runner can find it automatically. The check command validates the model digest, reference fixtures and build without running inference. The full experiment benchmarks all 11 configurations.

<details>
<summary>Required model SHA-256</summary>

```text
6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
```

The runner rejects checkpoints with a different digest, including requantizations with the same filename.

</details>

### Inspect a completed run

```bash
bash scripts/tt05.sh review
run="$(cat runs/tt05/latest)"
cat "$run/outputs.txt"
```

Each run saves its measurements in a unique directory under `runs/tt05/`.

| File | Contents |
|---|---|
| `summary.txt` | Throughput, agreement and diagnostic summary |
| `operator.tsv` | Isolated FFN timing |
| `audit.tsv` | Next-token agreement and score differences |
| `decode.tsv` | Generation timing, proposals and acceptance |
| `outputs.txt` | Generated text and token IDs |
| `build.txt` | Compiler, hardware, checkpoint and source hashes |

## Experiment history

Run these commands from the repository root. Set `TINY_GGUF` explicitly for historical model experiments.

| Experiment | Focus | Command |
|---|---|---|
| Observer | Deterministic dynamics and designed operators | `bash scripts/check.sh` |
| TT01 | Vocabulary row reuse and Rust inference | `bash scripts/tt01.sh lab tiny` |
| TT02 | Earlier model experiment | `bash history/tt02/run.sh "$TINY_GGUF"` |
| TT03 | Field, decoding and verification experiments | `bash history/tt03/run.sh field` |
| TT04 | Exact decoding and isolated FFN prediction | `bash scripts/tt04.sh exact` / `bash scripts/tt04.sh field` |
| TT05 | Live field prediction and speculative verification | `bash scripts/tt05.sh` |

TT03 also supports `decode` and `verify` in place of `field`. Historical experiments have their own requirements, documented in the corresponding guides.

- [TT01 measurements](../evidence/tt01/measurement.md)
- [TT04 experiment guide](../docs/TT04.md)
- [TT05 methodology and reproduction guide](../docs/TT05.md)
- [TT05 recorded benchmark](../evidence/tt05/summary.txt)

TT06 through TT09 use `bash scripts/tt06.sh` through `bash scripts/tt09.sh` with their default modes. TT10 through TT19 have full runs named `bash scripts/tt10.sh full` through `bash scripts/tt19.sh full`. Start with the relevant runner and experiment README. Historical stock comparisons have extra dependencies including jq and external engine builds.

- [TT11 paired verification](../native/tt11/README.md), [TT12 repair](../native/tt12/README.md), [TT13 guard](../native/tt13/README.md), [TT14 Rapid correction](../native/tt14/README.md)
- [TT15 vector kernels](../native/tt15/README.md), [TT16 fields](../native/tt16/README.md), [TT17 relay](../native/tt17/README.md), [TT18 Echo](../native/tt18/README.md), [TT19 paired decoding](../native/tt19/README.md)

## Research direction

The TT19 full run leaves 1.92 microseconds per token at the 600× goal. Simd spends about 199 microseconds on the six layers and 43 on vocabulary scoring. Both costs must fall while preserving the information that distinguishes different contexts.

A successful acceleration must improve measured committed-token throughput while preserving the reference token sequence. Improvements in isolated kernels, acceptance rates and raw arithmetic counts remain useful research evidence, with their own measurement boundaries.

TT05 covers six short prompts, 192 reference decisions and three timing rotations per prompt. Its measurements exclude calibration and prompt processing. Results apply to this pinned model and workload. General language quality, larger checkpoints, other hardware and parity with Ollama require independent experiments.

### TT24 — high-range search

The TT24 research engine independently evaluates compact recurrent field
and residual ranking candidates at 53×, 88× and 600× Dense throughput.
Run `bash scripts/tt24.sh fast horizon-v1` for the focused screen or
`bash scripts/tt24.sh exhaustive horizon-v1 28800` for the resumable
expanded grid. See [TT24 working principles and reproduction](../native/tt24/README.md)
and [first high-range screen](../evidence/tt24/fast/summary.txt).
Its fast candidate rates are **not faithful Dense-equivalent inference**;
the archived screen produced no complete-match high-range winner.

### TT25 — speed-constrained frontier

TT25 replaces the unconstrained repair sweep with persistent high-range
parent selection and one-parameter mutations. Run
`caffeinate -i bash scripts/tt25.sh search frontier-v1 1800 600`
and `bash scripts/tt25.sh report frontier-v1`. The default floor is 600×;
slower trials cannot become parents. See [TT25 working principles](../native/tt25/README.md)
and [archived search](../evidence/tt25/summary.txt). The first 500 trials
retained 424 approximate candidates, but none met the exact-reply gate.
