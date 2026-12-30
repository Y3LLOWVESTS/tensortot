# GFA08–12 source and evidence inventory

This inventory preserves the native CPU Glimmer research without requiring the original author's build or run directories. The benchmark implementations and recorded results remain distinct from the reproduction tooling.

## Completeness check (no model required)

```bash
bash scripts/gfa-repro-check.sh
```

The check validates the static research-file inventory and runs the GFA12 recorded-output audit. It does not benchmark, download or validate a checkpoint.

| Experiment | Implementations | Entry points | Evidence |
|---|---|---|---|
| GFA08 | native/gfa08, native/gfa07 and earlier Rust modules | scripts/gfa08.sh, scripts/gfa07.sh | evidence/gfa08, evidence/gfa07b |
| GFA09 | native/gfa09 | scripts/gfa09.sh | evidence/gfa09 |
| GFA10 | native/gfa10; standalone pilot script | scripts/gfa10.sh, scripts/gfa10-pilot.sh | evidence/gfa10 |
| GFA11 | native/gfa11, GFA10 CPU adapter, earlier Rust inventory | scripts/gfa11.sh, scripts/gfa11_budget.sh | evidence/gfa11 |
| GFA12 | native/gfa12 and GFA10 fold kernel | scripts/gfa12.sh, scripts/gfa12-build.sh, scripts/gfa12-summary.sh, scripts/gfa12-audit.sh | evidence/gfa12 |

The original GFA10 pilot is included byte-for-byte from the standalone shell script. It requires the pinned CPU build and four-step capture. From the repository root, specify `TT_ROOT="$PWD"`, the actual capture directory through `GFA_CAPTURE`, and `GFA_MODEL` pointing at the model when launching `bash scripts/gfa10-pilot.sh`. The archived pilot stdout was transcribed from the user's Terminal; it is an operator measurement, not tokens/s.

The GFA08–10 evidence directories archive small text/TSV output and provenance, not binaries, model data, raw activations or large engine logs. Historical absolute paths and original build digests are intentionally preserved as provenance; they are not required for new runs. GFA09's archived report fails bitwise Stock8 verification but matches Packed8, and GFA10 passes exactness without meeting its full-model speed gate. The GFA11 guide distinguishes projected throughput from actual small-model results. GFA12 distinguishes the matched three-token benchmark (9.44×) from the extended repetitive 24-token generation (1.576896 tok/s, only three stock-reference decisions).

## External and regenerated requirements

See [GFA12](GFA12.md) for the exact model SHA-256, external Ollama/llama.cpp pins, build requirements, full-model run flags and limits. See [GFA11 run guide](GFA11_RUN.md) for capture and small-model requirements. The implementation currently targets Intel macOS x86_64 with AVX2, FMA and F16C. A matching backend source checkout and CMake Unix Makefiles build produce the runtime libraries; no installed Ollama executable or private binary is needed. No compatibility or timing claim is made for Linux, ARM64 or different vector arithmetic.

The GFA12 run needs no historical GFA08 activation or stock-reference file: its stock executable creates a fresh reference. GFA10/GFA11 projection runs regenerate their four-step capture from the exact checkpoint using GFA08. Recheck the model explicitly before experiments. Raw checkpoint files and generated buffers stay local under ignored directories. Older archival checksums identify exact historical artifacts, whereas the new static inventory identifies the integrated source and evidence files.

The GFA12 source and evidence fingerprints are unchanged from the tested standalone kit. The GFA11 launcher has a small portability update (local model lookup and optional validated independently regenerated captures); its original source variants and the historical baseline manifest remain unchanged. The codebundle generator also includes Metal, Swift and WGSL source so future code-only bundles expose the existing GPU sources, which are not needed by GFA08–12.
