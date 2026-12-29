# GFA04 | Vectorized field corrections

Run `bash scripts/gfa04.sh` from the TensorTot root.

Requires the installed GFA03 and earlier TensorTot sources, recent stable Rust, Intel x86_64 macOS with AVX2/F16C and the same Q4_K checkpoint as GFA03. The launcher searches models/ and ~/Downloads/ or accepts GFA_MODEL. It reads the GGUF inventory and checks the two sampled SHA-256 digests and file size. This is sample validation only. For whole-file verification use `bash scripts/gfa03.sh verify` separately.

No network, model writes, or stored benchmark claims. Build output goes to build/ and each run gets a fresh private directory under runs/. Share report.txt and the relevant TSV if desired. A PASS describes correctness on this sample only. No text generation or tokens/s measurement.

The question is whether replacing GFA03's per-exception loop helps on exactly the same centered 3-bit bytes. Every 8-position mask selects a static shuffle. Expand the sparse nibbles, subtract (center + 4), zero unmarked lanes and multiply signed corrections by signed inputs in two rows at once. Add to the complement-table field dot. The rank table costs 2,048 resident bytes, separate from the payload. The float boundary stays in the model adapter.

Compare shared3 (GFA03) with simd3 (new) and packed (original AVX2). All three include their own input preparation for one gate/up pair. Prebuilt reuses the bank across repeats as a diagnostic only. The printed bank time includes allocation and release. Sample reading, encoding and audits are outside the timer. Four rotated passes of three repetitions, one worker, resident data. times.tsv shows paired packed/arm ratios, with 1000 meaning parity. Only a repeatable simd3 win over packed would justify a broader throughput test. No disk streaming in this screen.
