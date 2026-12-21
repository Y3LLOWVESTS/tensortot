# TensorTot TT40 · Carrying context through the decoder

Run `bash scripts/tt40.sh micro` on the Intel Mac from the TT35 checkout. No model conversion, external packages, downloads or Ollama rebuild are needed. The separate `check` mode uses one manufactured fixture. Only `micro` runs the checkpoint. This package combines the TT37–40 experiments in one binary. TT36 was conditional and is skipped.

## Why the change

In TT35 run micro.94BL1M the medians of 64 calls were 17.5245 µs for Three, 30.822 µs for Full16 and 46.619 µs for Half8. One Three call took 1452.924 µs. Looking only at pass totals made a palette appear faster on pass one. Only 131 of 864 digit blocks and 0 of 288 full three-digit blocks met the compact-table criterion. The prebuilt loop was expensive too. This experiment retains all three base-254 digits and all Q4 weights.

The transferable K8DNZ idea is to keep the exact information the next operation consumes and reuse a value only where its inputs really are identical. There is no inferred next token, fitted correction to a logit, or cross-request answer cache. The fixed-v1 check remains in force. The CPU adapter keeps TensorTot's existing floating-point operations. Nothing in this experiment changes K8DNZ, ARK4, the checkpoint or the original repository.

## Live paths

| Path | Work |
| --- | --- |
| Three | Source snapshot of the TT33 three-digit decoder used by TT34. Original packed Q4 gates, full intermediate, bounded TT12 head. |
| Relay | Four workers hand prepared activation blocks directly from gate/up to down on all six layers. Conventional prompt order, stored V and original head. |
| Flow | Select a feed-forward implementation per layer on development data. Independently screen prompt processing, first-layer value references and parallel output verification. Freeze everything before evaluating. |

All candidates use the same four-worker pool adapted from TT07. Three keeps the original arithmetic. The generic job transport hands each worker an exclusive typed slice and waits for all three helpers. No float buffer is reinterpreted as a digit buffer. The only special case is inside an already parallel prompt task, where the thread performs its own projection without a nested dispatch.

**TT37.** A worker finishes 32 matched gate/up rows in four groups of eight. It applies the unchanged gate and `quant::<3>` locally, including the exact scale and biases. Its six 112-byte blocks occupy 672 bytes, rounded up to 704 for cache-line separation. Four disjoint bundles occupy 2,816 bytes including padding. Three's shared array held 3,072 bytes. Down waits for all 24 blocks and adds the residual in place. Every down row still reads every block. Local scratch and digitization are charged.

**TT38.** The coupled variant issues the same activation word to two weight panels, with separate integer sums for gate and up. This gives the compiler a chance to reuse broadcasts. A product pair is bounded by 2 × 15 × 128 = 3,840. The 16-coordinate half sums fit signed 16-bit lanes at 30,720. The full dot and bias subtraction use 32 bits before Three's existing scaling. Every variant is compared with the corresponding Three residual, and a subset also checks the prepared digits, biases and scale bits directly.

**TT39.** Only an unrotated layer-zero V from the immutable first-token table can be referenced. Positions with the same token get distinct rotary keys and separate attention weights. A miss writes a normal row. All later layers retain their full KV writes. All old slots remain allocated, so the tag array adds 1,024 bytes of logical storage per live request. It can save a copy, never an attention term. Both short and long development measurements must support references.

**Causal prompt processing.** Process known prompt positions by layer, excluding the final prompt token. Publish the current layer's keys and values before the workers perform attention. Each query at position t reads exactly positions 0 through t. The final layer's previous prompt positions need only their KV writes. Those otherwise unused outputs are skipped. Prefixes shorter than four take the ordered route. Allocation and teardown of the temporary frames are timed. The final prompt token and all generated tokens run the complete network sequentially with the current cache.

**Output decision.** Keep the TT12 first 256 exact rows, anchor cutoff, four-bit upper bounds and rounding allowance. Each worker can refine its own survivors immediately and raise its local winning score. A score equal to a bound is retained. The four exact local winners are reduced by score, then smallest token ID. The audit checks the bounds and both winners against an exhaustive packed head on every scored reference position, including all 15,072 distinct rows. These sample checks do not establish universal equality with Dense.

## One controlled run

The runner uses the pinned stories15M-q4_0.gguf and TT21 manifests. It searches the local models directory, the source checkout recorded by TT35 and Downloads. Set `TINY_GGUF` for an explicit checkpoint. Only prompt IDs are used from TT21. The prior teacher data is hash checked as part of the cache. The calibration generates its own continuations from 16 separate seeds using Dense, preserving TT34's top-64 frequency ordering and 1,024-token table. Unused bridge training is omitted.

Development samples compare the complete feed-forward interval including down and residual, the two V paths, prompt preparation and winner selection. For each alternative, both full elapsed time and median must be at least 3% lower in both passes. A tie keeps the original operation. The 3% cutoff is a screening choice. Timing can vary by host load. `schedule.txt` records the actual frozen choices. Sub-choices that fail are never retried against evaluation data.

The scored set contains the TT34 micro starts plus eight separate inputs pinned in `reserve.tsv`. Numeric pieces prefixed with # specify literal vocabulary IDs. No evaluation continuation is used in training or supplied to the live decode function. The untimed audit uses Dense prefixes. It compares KV bits at all prompt and generation positions, Relay hidden states throughout, Flow hidden states at every decision, and exact packed-head winners. An invariant failure stops the run and writes `failure.txt`. A pre-existing Three disagreement with Dense blocks promotion.

Two independent passes reverse both case order and implementation order. Each run starts with empty KV. Wall time includes cache setup, prompt processing, all generated-token work, EOS and cleanup. Pre/body/head are amortized per emitted ID. The primary rate counts EOS for continuity. The second excludes EOS with unchanged elapsed time. Setup, one-time scheduling and reference audits are separate. The scheduling break-even estimate divides the incremental measured scheduling time by the mean observed per-ID saving.

**ADVANCE** requires 48/48 complete replies including the stop, identical repeats, Three agreement with Dense, at least 3% lower wall time in each pass, no aggregate slowdown on the eight reserved starts, and a median paired speed ratio above one. The two passes are 24 unique starts. **KEEP** retains Three. **HOLD** means the reference path failed the sample. A qualifying run is evidence for this model and workload only. The 400× line is a separate target.

## Evidence

`runs/tt40/latest-micro` points to the latest completed directory. Inspect `summary.txt` first. `calibration.tsv` and `schedule.txt` show what was tried and frozen. `references.tsv` records Dense and TeamDense times. `audit.tsv` reports aligned histories. `replies.tsv` records exact IDs, stop, first differing decision and elapsed times. `groups.tsv` separates historical, reserved and pooled measurements. `verdict.tsv` shows each gate. `build.txt` and `results.sha256` identify the build and results. No per-weight, per-layer or per-token timing stream is written.

The installer stages all changes in the TT35 checkout. It adds only `native/tt40` and `scripts/tt40.sh`. Reinstallation verifies existing copies and refuses divergent files. The original TT33 source required by the control is included in `three.rs` and is byte identical to the TT34 dependency. The other original source files are pinned by the compiler dependency list.
