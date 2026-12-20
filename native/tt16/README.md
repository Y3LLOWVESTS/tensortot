# TT16 · Compiling the opposing field for token generation

The target is 88× contemporaneous Dense throughput and every complete greedy reply identical. TT16 missed it. Warm Dense reached 900.40 tokens/s, giving a budget of 12.62 microseconds per token. Simd reached 4,010.87 tokens/s with all 106 replies matching. Orbit produced 394,943.59 candidate tokens/s with zero matching replies. The rates and per-prompt tables for every group are in `evidence/tt16`.

## Reproduce on an Intel Mac

Use x86-64 macOS with AVX2, FMA, Rust and Bash. Use the original stories15M-q4_0.gguf in models or set TINY_GGUF to its absolute path. The runner checks the file digest and the source manifest. No downloads or changes to weights are needed. In the repository root run

```bash
bash scripts/tt16.sh full
bash scripts/tt16-verify.sh latest
```

Use `check` to compile, `screen` for the warm group or `review` for the saved summary. `bash scripts/tt16-verify.sh` checks saved evidence without a model. The latest check also compares fresh ID hashes and independently recomputes rates from timers. Different toolchains may produce numerical differences. To supply more cold cases append the absolute path to a TSV containing the cap and comma-separated input IDs in two columns. Custom runs have different counts and hashes.

## Protocol

Single-sequence greedy decoding uses the TT04 Dense reference and four-thread TeamDense control. Two rotated warm repetitions cover 18 starts. The 48 extended starts also use a prepared prompt cache. Cold and novel groups of 16 each and eight additional holdouts include prompt processing. The holdouts were introduced in TT15 and excluded from calibration. Each decoder feeds back only its own IDs. The comparison occurs after generation. The EOS decision is charged but excluded from throughput. The 88× gate requires all groups to match and the slowest per-pass ratio across groups to reach the threshold. One-time fitting and compilation are disclosed separately. Results apply to TensorTot Dense on this checkpoint.

The separate audit replays 1,536 decisions on Dense histories. It never supplies answers to a timed path. Fold could name 1,304 winners and chose 547. Twin could name 1,420 and chose 642. Twin rescued 182 and lost 87 relative to Fold. At least 116 decisions still require access beyond this shortlist. Finite exact replies do not prove numerical identity for every possible input. See the field and decode subdirectories for the working principles and limitations.
