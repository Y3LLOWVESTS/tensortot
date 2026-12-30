# GFA08 | Real FFN input replay

GFA07B locked Adaptive at 20,992 of 479,232 logical visits on artificial sparse changes. GFA08 asks whether actual layer-zero gate/up activations have similar temporal coherence. It preserves all GFA07 sources and thresholds and checks their hashes against the GFA07B manifest before doing any work.

## Run

Requires Intel macOS with AVX2/F16C, Rust, CMake, Xcode command-line tools and the same pinned Glimmer checkpoint. The model is mmap-loaded on the CPU. The default four steps across eight teacher-forced sequences may still take several minutes with 8 GiB RAM. Capture is excluded from kernel timing. Set GFA08_STEPS=2 for the shortest real capture or 9 for closer alignment with GFA07B.

First run `bash scripts/gfa08.sh check` for the source lock and Rust build. Then `bash scripts/gfa08.sh` captures and replays if a Glimmer-compatible llama.cpp source checkout is available in vendor/llama.cpp or ~/Desktop/llama.cpp. For another checkout:

```bash
GFA_LLAMA_SRC="$HOME/path/to/llama.cpp" bash scripts/gfa08.sh
```

The locally installed Ollama 0.40.24 bundles llama.cpp 1.2.0-dev (commit 3ea58b123) with Muse Glimmer support. This experiment needs source headers and a matching engine build to expose its graph callback. An arbitrary upstream llama.cpp revision may lack the required architecture. An alternative is the matching Ollama source checkout, which builds its pinned llama.cpp and compatibility sources through its own CMake configuration:

```bash
git clone --depth 1 --branch v0.40.24 https://github.com/ollama/ollama.git vendor/ollama-gfa08
GFA_OLLAMA_SRC="$PWD/vendor/ollama-gfa08" bash scripts/gfa08.sh
```

The matching release tag and CMake configuration depend on the checkout being available; the adapter has not yet been compiled against it on the test host. If a build or capture fails, see the last error and the run's build.log or engine.log. The script does not modify the installed Ollama application or the GGUF. The first capture verifies the entire checkpoint digest with GFA03.

For a successful capture, replay without another model decode:

```bash
bash scripts/gfa08.sh replay runs/gfa08/capture.XXXXXX
```

Replace the directory with the printed path.

## Measurement

Each step submits one token from each of eight fixed, independent text sequences in ascending sequence ID order. This is teacher-forced causal inference, with the real engine maintaining each lane's KV state. It is a short prompt trace, not a free-running generation benchmark or representative corpus. The CPU graph observer requires both exact layer-zero Q4_K gate/up weight operands and a contiguous F32 input of shape 6656 by 8. It verifies the gate and up inputs by bits, validates sequence positions and stores the F32 frames. The capture assumes the engine's equal-length one-token-per-sequence batch retains ascending lane order; inspect this assumption if using a different engine revision.

The same engine's CPU Q8_K quantizer encodes those frames. Rust verifies the code/scale reconstruction and per-group sums, then extracts the 256 signed codes per block. It measures unchanged codes, 1–8 changes, rebuilds, unchanged scales and unchanged codes plus scale. The original GFA07 benchmark consumes the codes, keeps its own arithmetic, and records bitwise equality against its Packed arm on five rotated passes. Q8_K scales are deliberately excluded from this operator replay, so passing does not establish native llama.cpp logit or projection bitwise equivalence. Even with stable codes, a changed scale requires updating the native block contribution.

Compare Combined and Adaptive to Shared8 and Reuse. A 87.5% reduction versus Packed can already arise from eight-lane sharing alone. The decisive result is additional skipped visits versus Shared8, with speedup over Shared8 and Reuse. A result with mostly full rebuilds or no speed win is a valid negative finding. Do not promote to native integration unless the real traces show worthwhile reuse. Preserve the sparse/mixed controls, but don't confuse them with the captured result.

All capture data, hashes, token IDs and output stay in runs/gfa08 and runs/gfa07. Do not commit or publish the raw activations or generated binaries. No committed-token rate or physical memory traffic is measured.

## Preflight evidence

The Rust converter and unchanged GFA07 replay were checked locally using a two-step artificial Q8_K fixture against the real Glimmer weight sample. All expected transition counts matched (206 unchanged, one delta, one rebuild, one scale-only change), Combined visited 7,168 blocks as predicted, and 4,096 scores per arm matched by bits. This is a fixture check only. The artificial fixture was the preflight only. A subsequent four-step capture completed on the pinned Ollama engine (see the archived record below).

## Recorded Glimmer capture

The later four-step, eight-lane capture passed both activation and Q8_K checks. Combined and Adaptive each reduced logical visits by 87.50% compared with Packed, but by 0.00% compared with Shared8. This supports sharing the traversal rather than claiming incremental code reuse. See `evidence/gfa08` for the capture summary, timings, provenance and reference hashes. Raw activations are regenerated locally and are not committed.
