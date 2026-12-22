# GLIMMER02 — GGUF inventory and bounded SSD scan

## Reproduce

```bash
cd "$HOME/Documents/ChatGPT/K8DNZ/TensorTot_GPU09" &&
bash scripts/glimmer02.sh scan
```

Use `inventory` for metadata and tensor ranges only. Override the model location with `GLIMMER_GGUF`. No inference, weight transformation, model copy, or cache file is created. The scan uses one 16 MiB read buffer and requests uncached file I/O through macOS F_NOCACHE. It measures application read throughput, including read-call overhead, without claiming physical NAND traffic. The sample value is a lightweight read witness and does not authenticate the GGUF. The inventory validates tensor sizes and nonoverlapping in-file ranges for the supported GGML types.

## Local measured evidence

Run `runs/glimmer02/scan.ACoye3`, December 22, 2026. Intel MacBook Pro with 8 GB RAM.

| Measurement | Value |
|---|---:|
| GGUF file | 15,686,273,440 bytes |
| Tensor payload | 15,673,149,440 bytes |
| Stored scalar elements | 27,854,794,240 |
| Layers | 52 |
| Tensors | 731 |
| Q4_K tensors | 418 |
| F32 tensors | 313 |
| Width | 6,656 |
| FFN width | 19,968 |
| Vocabulary | 202,048 |
| Attention query / KV heads | 32 / 2 |
| Key and value head width | 128 each |
| Attention pattern | 39 local / 13 global, three local then one global |
| Layer payload | 272,311,296 bytes each |
| Total layer payload | 14,160,187,392 bytes |
| FFN projections across all layers | 11,662,589,952 bytes |
| Input embedding | 756,467,712 bytes |
| Separate output head | 756,467,712 bytes |
| Full file read | 13.122 s |
| Application read throughput | 1,195 MB/s |
| Maximum observed 16 MiB chunk read | 33 ms |
| System swap-out delta during scan | 0 pages |

The layers are individually contiguous and appear in ascending order, with no gaps between layers. The output matrix is stored before layer zero. The input embedding can be accessed by token row because the output matrix is separate. A dense single-token pass is therefore modeled as all layer weights plus the output matrix and final normalization (14,916,681,728 bytes), and a small embedding row read. This excludes metadata and unused embedding rows.

The observed SSD rate gives a best-case data-transfer estimate of about 12.5 seconds for this dense pass without resident weights. Keeping the output head and five layers resident would remove 2,118,024,192 bytes from the pass, yielding an estimated 10.7 seconds of I/O at the same throughput. These estimates exclude scheduling, compute and contention, and are not measured inference rates.

## Next implementation — GLIMMER03

- Begin with 16–64 MiB staging tiles or two contiguous layer buffers totaling 544,622,592 bytes (about 519 MiB).
- Use explicit reads against the immutable GGUF file and verify that scheduled data matches its source bytes. Measure ordered read-ahead with a bounded queue before integrating computation.
- Avoid caching every tensor or expanding weights. At context 512, full FP16 K/V storage across all 52 layers is 27,262,976 bytes, excluding engine overhead. Use small contexts and budget allocations individually.
- Prioritize Q4_K AVX2 kernels and a packed Metal path. The three FFN matrices account for about 78% of the modeled dense traversal, so both storage reuse and operator work matter. A shared GPU/CPU allocation must fit the same RAM budget; device availability must be tested in Terminal.
- Keep the separate head in a bounded cache only after measuring memory pressure. A 721 MiB head competes with layer residency.
- Introduce speculative verification after exact one-token inference is validated. Compare draft acceptance, discarded compute, bytes transferred per committed token, and greedy output against the stock reference.
- GLIMMER01 remains the fallible stock CPU baseline of 52.7 seconds per additional token (one successful two-token generation). GLIMMER02 establishes the observed storage bandwidth and layout. It does not claim acceleration of inference.

All generated manifests and logs remain under the ignored runs directory. No prior experiments were modified.
