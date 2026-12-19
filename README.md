# tensortot
>check NOTES.MD for latest results and instructions 

**Experimental Rust inference engine for faster local language models.**

tensortot investigates how much of a pretrained language model's computation can be eliminated, reused or predicted while preserving its original output. Inspired by the K8DNZ algorithm, the project explores deterministic weight fields, structural redundancy, selective matrix evaluation and speculative decoding.

The long-term research objective is **10× more committed tokens per second** for single-sequence inference on the same hardware, with the original model determining every emitted token.

Development currently targets Intel macOS and uses a quantized TinyStories model as a reproducible testbed. The original GGUF weights remain intact throughout every experiment.

## Research highlights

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
| [Initial](evidence/tt05/first/summary.txt) | 913.1 | 1,241.1 (**1.36×**) | 221.6 (0.24×) |
| [Clean checkout](evidence/tt05/summary.txt) | 879.0 | 1,278.4 (**1.45×**) | 225.8 (0.26×) |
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

See [TT05 methodology](docs/TT05.md) for the equations, calibration procedure, controls and verification details.

## Getting started

### Requirements

- Intel Mac (x86-64) with AVX2
- macOS Command Line Tools
- Bash and Rust (tested with rustc 1.96.1)
- The exact `stories15M-q4_0.gguf` model for inference experiments

TT05 runs locally and offline using the Rust standard library and macOS system libraries. It requires no Ollama service, Python, external K8DNZ checkout or previous benchmark runs. Model weights are supplied by the user and are excluded from the repository.

### Clone and inspect the recorded results

```bash
git clone https://github.com/Y3LLOWVESTS/tensortot.git
cd tensortot
bash scripts/tt05.sh review
```

The review command works without model weights. It prints the latest successful local summary or the bundled measurement on a fresh checkout.

### Reproduce the benchmark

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

- [TT01 measurements](evidence/tt01/measurement.md)
- [TT04 experiment guide](docs/TT04.md)
- [TT05 methodology and reproduction guide](docs/TT05.md)
- [TT05 recorded benchmark](evidence/tt05/summary.txt)

All current experiments can be accessed from the tensortot `main` branch. Older documentation may reference a historical development branch.

## Research direction

The next phase will investigate predictors trained for token-decision preservation, confidence-based selection of layers and channels, and lower-cost verification. Comparisons against principal-direction and conventional numerical methods will help determine which gains are attributable to the K8DNZ mechanism.

A successful acceleration must improve measured committed-token throughput while preserving the reference token sequence. Improvements in isolated kernels, acceptance rates and raw arithmetic counts remain useful research evidence, with their own measurement boundaries.

TT05 covers six short prompts, 192 reference decisions and three timing rotations per prompt. Its measurements exclude calibration and prompt processing. Results apply to this pinned model and workload. General language quality, larger checkpoints, other hardware and parity with Ollama require independent experiments.

