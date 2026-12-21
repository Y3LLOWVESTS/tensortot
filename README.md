# TensorTot

Experimental Rust inference research for single-sequence generation, inspired by the deterministic fields of K8DNZ. TensorTot explores weight reuse, quantized arithmetic, attention-state preservation, context-dependent fields and efficient GPU execution. All current generation benchmarks use the same pinned TinyStories checkpoint.

## Performance highlights

Measured on a 2019 Intel MacBook Pro with a Core i5-8257U, AVX2/FMA and Intel Iris Plus Graphics 645. These are measured results on one small model and defined prompt sets.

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

## Build and run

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

## Research archive

- [Historical CPU results, saved recipes and reproduction guide](docs/EXPERIMENT_HISTORY.md) — TT01–TT26, including the high-throughput draft frontier and the complete-match controls.
- [Frozen candidate registry](research-models/README.md) — individually runnable field recipes and their evidence.
- [Original TensorTot build plan](tensortot_Build_Plan.md) and [observer pilot](evidence/pilot.txt) — K8DNZ-inspired research foundations.

Experiments preserve the original GGUF and sampler within their declared comparison adapter. Report synthetic operator timing, autonomous draft throughput, verified token throughput and external baseline performance separately.
