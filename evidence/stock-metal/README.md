# Stock llama.cpp and Ollama baseline — 2026-12-21

Hardware: 2019 Intel MacBook Pro, Core i5-8257U, Iris Plus Graphics 645, four benchmark threads. Checkpoint: stories15M-q4_0.gguf, SHA-256 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04.

Standalone llama.cpp commit 71cc0a444e7dd81c600c660a3a863158bc7e2ddf, Release, AppleClang 17.0.0.17000604, GGML_METAL=ON, BLAS via Accelerate, OpenMP unavailable. Benchmark request: -ngl 99 -p 128 -n 64 -r 3. Relevant results transcribed from the terminal output:

```text
ggml_metal_device_init: GPU name:   MTL0 (Intel(R) Iris(TM) Plus Graphics 645)
ggml_metal_device_init: simdgroup reduction   = true
ggml_metal_device_init: simdgroup matrix mul. = false
ggml_metal_device_init: has unified memory    = true
ggml_metal_device_init: has tensor           = false
ggml_metal_device_init: recommendedMaxWorkingSetSize  =  1610.61 MB

| model           |      size |  params | backend  | threads |  test |                 t/s |
| llama ?B Q4_0   | 17.50 MiB | 24.41 M | MTL,BLAS |       4 | pp128 | 1093.55 ± 135.76 |
| llama ?B Q4_0   | 17.50 MiB | 24.41 M | MTL,BLAS |       4 |  tg64 |   141.47 ± 0.81 |

build: 71cc0a4 (1)
```

The recorded output detected Metal and reported MTL,BLAS. It did not include a layer-level placement log. These are synthetic benchmark results, without generated-text agreement checks. The 2.98× ratio (421.6 / 141.47) is a cross-workload observation; a controlled stock inference speedup remains unmeasured.

Ollama 0.40.24, model tensortot-stock:latest, llama.cpp runner, raw prompt "Once upon a time, there was a little boy", temperature 0, 128-token context, 64-token generation limit. First run 1,127.0 tok/s, second run with num_gpu=99 1,614.4 tok/s. Both reported 100% CPU and produced the same response. Server log reported no usable GPU. Rates use eval_count / eval_duration, excluding prompt and load time. Reply equivalence to TensorTot was not audited.

## Reproduce the stock benchmark

From the TensorTot root with Git, CMake and Apple command-line tools installed. The commands below use the exact stock commit and a local ignored build directory. If you already built the same revision, use its existing llama-bench executable with the options below.

```bash
export TINY_GGUF="${TINY_GGUF:-$PWD/models/stories15M-q4_0.gguf}"
test "$(shasum -a 256 < "$TINY_GGUF" | cut -d ' ' -f1)" = 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 &&
mkdir -p build/llama-stock &&
git init build/llama-stock/source &&
git -C build/llama-stock/source fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 71cc0a444e7dd81c600c660a3a863158bc7e2ddf &&
git -C build/llama-stock/source checkout --detach FETCH_HEAD &&
cmake -S build/llama-stock/source -B build/llama-stock/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON &&
cmake --build build/llama-stock/build --config Release --target llama-bench -j 4
```

Run the Metal benchmark and a CPU-only control using the same build.

```bash
build/llama-stock/build/bin/llama-bench -m "$TINY_GGUF" -ngl 99 -t 4 -p 128 -n 64 -r 3
build/llama-stock/build/bin/llama-bench -m "$TINY_GGUF" -ngl 0 -t 4 -p 128 -n 64 -r 3
```

The standalone CPU control is proposed for reproduction and has no recorded result here. Save build revision, backend/offload logs and both benchmark tables. Future matched tests should measure actual greedy replies on identical prompts, context and stop limits, time prefill plus generation, and compare emitted tokens independently.
