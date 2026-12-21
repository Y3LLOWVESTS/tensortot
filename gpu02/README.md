# GPU02 • Batch-one Metal decoder

Run `bash scripts/gpu02.sh micro` in the integrated TensorTot root on the Intel Mac. The optional `full` mode uses all 32 TT41 starts. CPU experiments, GPU01 and its portable wgpu backend stay as installed. This adapter uses AVX2 and FMA to race the existing Flow baseline and targets macOS Metal. It does not supply a new non-Apple decoder. The fixed-point observer and checkpoint are unchanged.

## Why this experiment

The pre-branch probes progressed from single-row work to cooperative rows to 16 independent dispatches per command. Probe 3 cut synchronous wall time by about 2.1–3.25× on those synthetic shapes. Even its best batched time of 65.35 µs still exceeded its corresponding CPU time of 28.37 µs. Those measurements did not exercise the KV cache, a vocabulary search or dependent tokens.

GPU01 on the Iris Plus 645 compared a real layer-zero FFN with a 14.93 µs CPU median. Native FP32 took 362.84 µs wall and 170.17 µs on device. The difference of 192.67 µs includes submission, waiting and other host costs. Q4 tile took 592.91 µs wall and 402.00 µs device. The integer dots passed but activation digits and scales diverged. The portable backend used the same Metal adapter with a separate submission and mapping path and lacked device timestamps. Its wall measurements alone cannot isolate shader speed.

TT41 Flow delivered 3,776.2 tokens/s over 64 replies. Ten times that rate allows 26.48 µs per token. The packed body contains 5,971,968 coefficients. Codes and expanded scales occupy 3,732,480 bytes. The 15,072 distinct output rows require another 4,883,328 bytes of codes and scales. At that target, one read per coefficient would represent about 325 GB/s of logical reads, before prompts and attention. Actual DRAM traffic depends on caching. The reference for each verdict is the new same-run CPU measurement.

## What changed

* Export the original fused matrices once. Metal-F32 expands the exact Q4 weights at setup. Metal-Q4 reads paired nibbles and one scale per 32 coefficients with floating-point activations. Both stay resident for the trial.
* Sixteen lanes split each dot in the original Dense accumulation order. Gate and up share a dispatch with SiLU. A group per head rotates Q and K, appends KV and computes causal attention. Softmax exponentials are parallel. Reductions preserve order. Fast math is disabled. Transcendentals and rounding can still vary across devices.
* The Q8 head uses contiguous groups of four signed weights across adjacent rows, scores all distinct rows and resolves ties to the earliest token ID. Two reductions keep the winner on device. Only prompt IDs initialize a request.
* A serial compute encoder orders 42 dispatches per prompt position plus three for each generated decision. There are seven parameter updates per generated position. Eight dependent positions share one command buffer. Each request has its own causal history. No independent batch, draft acceptance, CPU fallback, prompt reuse or teacher injection is credited.
* The CPU waits at chunk boundaries. EOS makes the remaining dispatches in a chunk idle. Their cost is charged. This measures time to complete an entire reply. It does not promise the same latency for a caller that requires each token to be delivered immediately.

## Reading the result

Micro uses zero-based TT41 indices 0, 7, 16, 23, 24, 26, 30 and 31 with the original limits. Four come from the final reserve. Two passes reverse both request order and the order of the three contenders. Dense supplies independent greedy gold on each pass. Flow uses the frozen TT41 schedule. Setup and calibration are reported separately. The one-versus-eight calibration is illustrative. The split device measurements replay the final warm-up position three times in separate commands. They include command-level GPU overhead and are excluded from throughput.

The measured numerator counts generated non-EOS IDs. The denominator includes input preparation, prefill, all model steps, submission, waits and result collection. Device and encoding times are diagnostics within wall time. Never add them to wall time. Audit work is outside all timers. The first pass poisons old GPU state before each timed request to expose stale reads. Every request is checked against Dense including EOS and length. Cache comparisons cover both keys and values at all six layers up to and including the input that produced the first differing ID.

A result qualifies only with all Flow and candidate replies identical to Dense and a maximum absolute candidate KV difference at most 0.001. This diagnostic tolerance does not imply bitwise state equality. Both mirrored wall ratios must exceed 1 for a speed win or reach 10 for the 10× sample goal. Treat all rates with mismatches as diagnostic. No default is changed. A normal exit means the measurement finished, including a negative result.

Each unique run directory contains summary.txt, build.txt, replies.tsv and results.sha256. The TSV records output IDs, first difference, timing in nanoseconds and KV drift by layer. A zero device time means unavailable. Keep the run directory local. If device time dominates, compare the split body and head. If encoding dominates, investigate reusing dispatch commands. If complete matches fail, inspect the first difference and per-layer drift before further speed tuning.
