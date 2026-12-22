# GLIMMER04 — Packed Q4_K shared traversal

Run from the TensorTot_GPU09 checkout on vision/fixed-frustum-v1:

```bash
bash scripts/glimmer04.sh micro
```

The checkpoint is opened read-only. Override its location with GLIMMER_GGUF.
Use `bash scripts/glimmer-model.sh check` once to verify the exact checkpoint
(SHA-256 ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91).
The inventory is regenerated using GLIMMER02, validating the actual offsets
and tensor sizes before the operator executes. No weights are copied to disk,
no dependencies are installed, and no previous experiments are modified.

## Transfer from TinyStories

- TT40: unsigned nibble × signed activation AVX2 arithmetic, with exact
  widened integer group products and precomputed activation sums.
- GPU09/GPU10: independent position accumulators share a packed weight load.
  Apply the same principle to 2, 4 and 8 inputs. These are CPU operators;
  neither TinyStories Metal shaders nor its vocabulary-specific draft table
  can be used directly on Glimmer.
- GLIMMER03: two bounded buffers overlap reads and worker computation,
  using row-aligned tiles no larger than 16 MiB each. Four scoped worker
  threads process disjoint rows.

For each Q4_K block of 256 weights, the packed representation has two FP16
scales, 12 bytes of scale/min fields, and 128 bytes of nibbles. Each of the
eight groups contains 32 weights, with reconstructed value
d * s[g] * q[k] - dmin * m[g]. The operator forms integer sums of q[k] * x[k]
and x[k], then applies the block scales. Pair products fit signed 16 bits;
group-scaled sums use signed 32 bits. FP16 scales are converted with F16C
and output reduction uses FP32 in this isolated inference-math adapter.
The packing follows the upstream llama.cpp Q4_K implementation
(https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c).

The inputs are eight deterministic signed-byte vectors, not transformer
hidden states. They are reused across all arms. The reference directly
reconstructs each weight in FP64 and multiplies by the fixture input on
three rows per matrix. Every output is checked bitwise against the
single-input serial result for all four other schedules. The scalar
reference shares the scale/min unpack helper, but not the SIMD dot or FP16
conversion. Neither equality to stock llama.cpp's quantization/reduction
nor equality of model logits is established.

## Local micro evidence

Actual layer-zero gate/up/down tensors: 224,280,576 packed bytes per
traversal. Eight independent matrix-vector products per arm.

| Run | Serial single | Tandem single | Shared 2 | Shared 4 | Shared 8 | 8 vs tandem |
|---|---:|---:|---:|---:|---:|---:|
| micro.oraAQZ | 0.688 s | 0.588 s | 0.289 s | 0.162 s | 0.138 s | 4.263x |
| micro.SqbAAs | 0.795 s | 0.634 s | 0.307 s | 0.164 s | 0.155 s | 4.077x |
| micro.bf1BnE | 0.936 s | 0.740 s | 0.373 s | 0.190 s | 0.149 s | 4.968x |

All three runs: 372,736 output scores in each of four bitwise comparisons,
72 sampled scalar reference scores, zero system swap-outs. The first
run's timing wrapper failed to query macOS kern.clockrate inside the
sandbox after the benchmark finished. The second and third runs used time -p and
exited successfully. The report is kept in each run directory.

Shared eight uses one eighth of the application-requested weight bytes
of eight independent traversals. F_NOCACHE is requested; these byte
counts do not establish actual NAND traffic. Per-matrix schedule direction
alternates; this is a small screening run, not a mirrored study of each
matrix. Staging is bounded at 32 MiB, excluding activation/output,
thread stacks and operating-system memory.

The full mode screens all 156 FFN matrices and is intentionally opt-in;
it is expensive (roughly 268 GB of requested reads) and is not needed
to reproduce the micro results. No full mode result is claimed.

## Decision

The operator transfer passed. The eight-input path is about 4.1–5.0x
against the same single-input tandem streaming implementation. This is
not a token-generation speedup, and no acceptance rate is measured.
The fivefold end-to-end target remains open. One eight-position speculative
pass earns eight emitted tokens only if verification accepts the needed
proposals. Implement causal attention and cache rollback with the actual
Glimmer architecture, reproduce single-token logits/IDs against the stock
engine, then measure accepted output tokens, timing and rejected work.
Avoid a full-model expanded cache and do not reuse a TinyStories draft
table trained on a different tokenizer.
