# GFA11 run guide

Use the TensorTot repository root. The GFA11 experiments are focused Glimmer projection/FFN/weight-field probes and separate SmolLM2 greedy proposal tests, not full Glimmer generation. GFA12 is the full-model single-sequence experiment.

## Review and run

```bash
bash scripts/gfa11.sh review
bash scripts/gfa11_budget.sh
```

The review commands use archived evidence and do not load a model. For new measurements on Intel macOS, complete the pinned GFA08 dependency build and capture using the instructions in [GFA12](GFA12.md). Use the four-step capture and specify its actual printed path. Build the GFA10 CPU adapter once.

```bash
bash scripts/gfa10.sh check
GFA_CAPTURE="$PWD/runs/gfa08/capture.REPLACE" bash scripts/gfa11.sh check
GFA_CAPTURE="$PWD/runs/gfa08/capture.REPLACE" bash scripts/gfa11.sh wide
```

The default source and activation locks require exact archived activation bytes, not identical machine-specific builds. If locally regenerated values differ, `GFA11_REGENERATED=1` explicitly permits an independent capture with a validated local capture manifest, pinned engine, four steps, eight lanes, expected model size and expected activation sizes. Local scores still face the same strict comparison gates; that mode records new capture digests rather than claiming equality to the historical fixture. Verify the model with `bash scripts/gfa12.sh verify` first. `GFA11_ARCHIVE=1` is only for checking the exact original machine's artifacts.

| Mode | Scope |
|---|---|
| check | Check source and capture locks without inference |
| fresh | Compare mapped one, explicitly read one, and explicitly read eight |
| wide | Compare mapped one against streaming 16 and 24 inputs |
| slice | Single-input equivalence, direct compact arithmetic, overlap and widths |
| field | Integer-only fixed-v1 and exact rANS on held-out weight slices |
| draft | SmolLM2 proposal checks plus tiled repeat control |
| edit | SmolLM2 comparisons of cached edit proposals at widths 8 and 16 |
| ffn | Complete FFN blocks at layers 2, 31 and 0 with adjacent cold controls |
| cold | Adjacent cold one-input FFN controls |
| quick | fresh, wide, slice, field, draft and edit |
| review | Recorded summary of original probes |

The optional SmolLM2 file belongs in `models/SmolLM2-135M-Instruct-Q4_K_M.gguf`. The launcher checks its SHA-256 before draft/edit/quick. See [GFA11](GFA11.md) for workload definitions and limitations. Use `GFA_MODEL` for an alternate Glimmer location. For cold estimates the budget script excludes windows already resident at the check; do not purge system caches to force timing results.

New outputs are under `runs/gfa11` or `GFA11_OUT`. The archived original runs, earlier source variants and measured results are retained in `evidence/gfa11`. The repository does not include raw model bytes, build products or machine-specific activation files.
