# GFA05 | Exact temporal updates

Run `bash scripts/gfa05.sh` from the TensorTot root.

Requires the installed GFA03 and earlier TensorTot sources, recent stable Rust, Intel x86_64 macOS with AVX2/F16C and the same Q4_K checkpoint as GFA03. The launcher searches models/ and ~/Downloads/ or accepts GFA_MODEL. It reads the GGUF inventory and checks the two sampled SHA-256 digests and file size. This is sample validation only. For whole-file verification use `bash scripts/gfa03.sh verify` separately.

No network, model writes, or stored benchmark claims. Build output goes to build/ and each run gets a fresh private directory under runs/. Share report.txt and the relevant TSV if desired. A PASS describes correctness on this sample only. No text generation or tokens/s measurement.

## What the inputs mean

By default read the model's actual token embeddings for IDs 13796 and 26 (" Paris" then ".") from the earlier CPU run. Decode the finite half-scale headers exactly at 2^24, then quantize both vectors to signed bytes with one common absolute peak and nearest rounding, ties away from zero. This deliberately small proxy does not include attention or normalization. It cannot establish sparsity at the FFN input. The separate synthetic control exercises unchanged blocks, the full -128 to 127 signed change, and both sides of the update threshold.

For a real replay set GFA_TRACE to a local binary file of 2 through 64 consecutive layer-0 gate/up input vectors from one sequence, already quantized to 6656 signed bytes each, row-major, no header, no scales. The trace replaces the proxy. Only the byte count is checked. The caller establishes provenance and channel order. The kernel operates on the supplied integer vectors before external activation scaling. No activation capture is performed. The run records the input digest without copying the trace.

## Formula and accounting

For every row and 256-column block, cache U = sum(s*q*x), V = sum(z*x) and the rounded contribution d*U - m*V. For each changed coordinate add s*q*delta to U and z*delta to V. Signed i16 differences cover -255 through 255. Rebuild the block with AVX2 when more than eight coordinates change. A zero delta reuses the contribution. Reduce blocks in the original order to avoid float drift. Compare all score bits at every step against the packed kernel.

Counts describe input blocks after step one, before multiplying by the number of rows. Both arms include input preparation and the first full projection. Reuse also pays for cache allocation, difference detection, updates and release. Four alternating passes, whole-sequence wall times, median paired packed/reuse ratio. The cache size is for these 256 sampled output rows. The cutoff is provisional. A control speedup alone provides no evidence of a real decode win.
