# GFA07 | Shared weights and incremental updates

Run `bash scripts/gfa07.sh` from TensorTot on x86_64 macOS with AVX2, F16C, recent stable Rust and the GFA03/GFA05 sources installed. Use the same Q4_K file as GFA05 under models/ or ~/Downloads/, or set GFA_MODEL. The script checks file size, tensor metadata and two pinned sample hashes. Use the existing GFA03 verify command for whole-file authentication against its pinned digest.

## Read the result

Compare combined and adaptive against shared8 first. Above 1.000x favors the candidate. Check the other comparisons to packed and reuse on the same workload. A win over both single optimizations on representative data would justify a larger test. The earlier single-stream and multi-worker speedups cannot be multiplied.

One CPU worker processes 128 sampled layer-zero gate rows and 128 up rows, 26 Q4_K blocks per row. Inputs are eight independent lanes at each step. Each lane has its own history. Single-stream generation cannot assume eight future tokens are known. No inference, disk throughput, down projection or token rate is measured.

## Five arms

- packed executes the original AVX2 single-input projection separately per lane.
- shared8 executes the original eight-input projection per step.
- reuse replays the original GFA05 kernel independently per lane, one lane at a time.
- combined classifies each input block once across output rows. Unchanged lanes retain their slots. For 1 through 8 changes the original GFA05 update adds s*q*delta and z*delta to integer U and V. For more changes an AVX2 loop unpacks each group once for all lanes needing a rebuild. Each slot holds U, V and its rounded block contribution. Reduce in original block order.
- adaptive uses combined until at least 90 percent of lane-blocks require a full refresh with a valid cache. Then it uses shared8 for that step, invalidates the cache and rebuilds it on the next step. This conservative heuristic may alternate during sustained dense input. Neither threshold has been tuned.

## Workloads

The default proxy uses 16 real embedding rows with one common peak scaling. Only the first lane uses the previous recorded token pair. Seven additional ID pairs are fixed fixtures. The proxy is deliberately short and does not represent post-attention FFN activity. To replace it set GFA07_TRACE to a binary file with 2 to 64 steps of eight layer-zero gate/up input vectors per step. Order is step, lane, channel. Each vector is 6656 signed bytes with no header or external scales. Keep lane identities stable across steps. Trace capture and provenance are external. This format differs from the single-lane GFA05 trace.

The sparse control staggers changed blocks across lanes. The mixed control includes zero, one, eight, nine and dense changes plus two consecutive dense steps to exercise invalidation. Input counts exclude cold initialization. Both controls are synthetic.

## Accounting

One warmup per arm and five rotated passes. Each timed invocation starts with empty temporal state and includes input preparation, allocation, scheduling, projections and release. Comparisons, model reads and fixture creation are outside timing. Every score is compared by bits to packed after every pass. Median times cover the whole batch sequence. Ratios are medians of paired pass ratios. See times.tsv for raw nanoseconds and peak slot payload excluding allocator overhead, inputs and scratch. Independent reuse holds one lane of slots at a time, combined and adaptive hold all eight.

Visits are logical 144-byte block opportunities. Packed and independent reuse traverse every lane-block, including unchanged cache checks in reuse. Shared8 traverses once per block per step. Combined counts a block once when any lane needs weights. Sparse updates may read only a few bytes or revisit a block. Block-equivalent bytes are a scheduling metric, never a hardware traffic measurement. Slot storage is for this sample only. All run output stays under runs/gfa07/.
