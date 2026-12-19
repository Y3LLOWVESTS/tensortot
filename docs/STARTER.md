# tensortot

A standalone Rust lab for testing whether mathematical weight fields can speed up local LLM generation. The goal is a tenfold increase in verified tokens per second. Full-model generation remains unmeasured.

Start with [the build plan](tensortot_Build_Plan.md). Use Rust 1.96.1 or a suitable stable release. The local experiments need no downloads or packages.

```bash
shasum -a 256 -q -c SHA256SUMS &&
cargo run --release --locked --offline --quiet &&
bash time-field.sh
```

With the two frozen GGUF files in Downloads, verify the weights and time exact row reuse.

```bash
bash run.sh &&
bash time-head.sh
```

The optional SmolLM2 i1 gate window is read from the existing K8DNZ corpus if available. Alternative paths can be supplied as the first, second and third arguments to run.sh. The script checks the SHA-256 hashes. No model files are included or modified.

The model-free timing compares dense i64, shared i64 and slope-change i64 execution on a deliberately structured matrix. The head timing compares two integer Rust paths on real Q8_0 output weights with synthetic input vectors. The raw measurements live under evidence. The current CLI checks its invariants during execution.

Section 7 gives the separate llama.cpp setup. The next experiment measures serial and batched verification at matched context depths. Keep all new work in this folder.
