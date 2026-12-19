# tensortot

Can a small predictor skip most of a transformer's feed-forward work and still produce the same text? **tensortot** tests that question in Rust, one sequence at a time, on Intel macOS. The TT05 experiment runs a K8DNZ-inspired predictor inside a six-layer TinyStories decoder and compares its output with dense greedy decoding.

**Dense decoding remains the fastest option that reproduced all six reference replies.** The predictor made the isolated feed-forward calculation 4.52× faster in the clean checkout. In live generation it reached 1.45× dense throughput, but every reply changed. Checking drafts with the dense decoder restored all six replies at 26% of dense throughput.

## Review the results without a model

From the repository root, run

```bash
bash scripts/tt05.sh review
```

This prints the latest successful local summary, falling back to the [bundled benchmark](evidence/tt05/summary.txt). To see the bundled numbers even after a local run, use `cat evidence/tt05/summary.txt`.

## Reproduce TT05

Use a complete checkout with the saved token ID fixtures, an Intel Mac with AVX2, macOS Command Line Tools and native Rust (tested with rustc 1.96.1). TT05 runs offline using the Rust standard library and macOS system libraries. It requires no Ollama service, separate K8DNZ checkout or prior runs.

Supply your own **`stories15M-q4_0.gguf`**. The runner searches `models/` first, then `$HOME/Downloads/`. To use another location, set `TINY_GGUF` to the absolute file path. That setting overrides both search locations.

Expected SHA-256 is `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04`. The runner rejects other checkpoints, including different quantizations with the same filename.

Run these commands from the repository root. The first checks the model, saved IDs and build without running inference. The second benchmarks all 11 configurations.

```bash
bash scripts/tt05.sh check
bash scripts/tt05.sh
```

For comparable timings, use AC power and a similar background CPU load. To inspect the generated token IDs and approximate text after a successful run, use

```bash
run="$(cat runs/tt05/latest)"
cat "$run/outputs.txt"
```

Each launch gets a separate directory under `runs/tt05/`. Start with `summary.txt`. Use `audit.tsv` for next-token agreement, `decode.tsv` for timing and draft acceptance, `operator.tsv` for isolated feed-forward measurements and `build.txt` for the host, compiler and hashes. Model weights and generated replies stay local.

## Results

Throughput is committed output tokens per second. Each speed ratio compares a mode with dense decoding **in the same run**.

| Run | Dense | Predictor (`mapped2`) | Verified drafts (`verified4`) |
|---|---:|---:|---:|
| [Initial](evidence/tt05/first/summary.txt) | 913.1 | 1,241.1 (1.36×) | 221.6 (0.24×) |
| [Clean checkout](evidence/tt05/summary.txt) | 879.0 | 1,278.4 (1.45×) | 225.8 (0.26×) |
| Local repeat | 829.8 | 1,153.0 (1.39×) | 183.5 (0.22×) |

The local repeat is included for timing context. The first two runs have tables in the repository. All three produced the same agreement counts.

| Configuration | What changed | Same-prefix matches | Identical live replies |
|---|---|---:|---:|
| `dense` | Full feed-forward network in every layer | 192/192 | 6/6 |
| `mapped0` | Prediction alone | 25/192 | 0/6 |
| `mapped2` | Prediction plus two corrected groups per layer | 38/192 | 0/6 |
| `mapped6` | Six corrected groups per layer | 50/192 | 0/6 |
| `middle2` | Two corrections in layers 1–4 only | 65/192 | 0/6 |
| `last2` | Two corrections in the final layer only | 131/192 | 0/6 |
| `orbit2` | Regular waves | 18/192 | 0/6 |
| `shuffle2` | Shuffled waves | 19/192 | 0/6 |
| `signed2` | Sign-only mapping | 36/192 | 0/6 |
| `pca2` | Principal directions | 38/192 | 0/6 |
| `verified4` | Dense verification of up to four draft tokens | See acceptance below | 6/6 |

**Same-prefix agreement** measures whether the candidate chooses the same next token when fed the dense reference history. **Live agreement** requires every token ID and the reply length to match when the decoder feeds its own choices back in. Even the best approximate mode, `last2`, changed every reply. In one `mapped2` example the decoder generated 32 spaces.

The workload covers six prompts with 32 reference decisions each and three timing rotations per prompt. Throughput includes drafting, corrections and cache rewinds. It excludes compilation, calibration and prompt processing. These short tests measure agreement with this checkpoint's greedy decoder. They cannot establish general language quality or parity with Ollama.

## How the shortcut works

1. **Predict the layer update.** Paired samples half a turn apart on the K8DNZ frustum inspire a set of wave features. The adapter fits a predictor using 16 features and 384 dense calibration states per layer. The emitted color pair checks the deterministic observer. It never selects a vocabulary token.
2. **Correct selected channels.** Each layer has 768 feed-forward channels in 24 groups of 32. The predictor ranks groups by expected error reduction. In `mapped2`, the decoder recomputes 64 channels and adds the difference between their actual and predicted contributions. Attention and vocabulary selection still run, so the full decoder gains less than the isolated calculation.
3. **Verify drafts for exact output.** In `verified4`, the predictor proposes up to four tokens. The dense decoder accepts the matching prefix and supplies the first correction on disagreement. Only **114 of 1,797 proposals (6.34%)** were accepted across the timed repetitions. Rejected proposals consumed time without adding output tokens.

The principal-direction control tied the mapped predictor at 38/192 decisions. The experiment leaves the contribution of the frustum geometry unresolved. The original weights remain available throughout, and the fitted variants and expanded columns add about 8.1 MB of array storage. TT05 measures inference speed and fidelity, with no claim of model compression.

**Next experiment:** improve next-token agreement and draft acceptance, then measure whether verification beats dense throughput while preserving every output ID.

## Earlier experiments

For the historical model runs, set the model path explicitly. The example assumes the file is in Downloads.

```bash
export TINY_GGUF="$HOME/Downloads/stories15M-q4_0.gguf"
```

| Experiment | Command |
|---|---|
| Integer observer and designed operators | `bash scripts/check.sh` |
| TT01 Rust lab | `bash scripts/tt01.sh lab tiny` |
| TT02 model experiment | `bash history/tt02/run.sh "$TINY_GGUF"` |
| TT03 field, decoding or verification | `bash history/tt03/run.sh field` (replace `field` with `decode` or `verify`) |
| TT04 isolated feed-forward predictor | `bash scripts/tt04.sh field` |
| TT04 exact comparison | `bash scripts/tt04.sh exact` |

See the [TT05 method and reproducibility guide](docs/TT05.md) for equations, timing boundaries and historical dependencies, the [TT04 guide](docs/TT04.md) for earlier controls, and the [release checklist](docs/TT05.md#before-publishing) before publishing.
