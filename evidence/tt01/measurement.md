# TT01 · TinyStories pilot · 18 December 2026

One CPU thread on Intel macOS 15.7.7, Rust 1.96.1, opt-level 3, target-cpu native, overflow checks enabled. The source model SHA-256 is `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04`. This is the isolated Rust adapter with precomputed FP32 block scales on both paths. The comparison changes only the vocabulary projection. The generator worked from the frozen GGUF, a fresh per-request KV cache and real hidden states.

| Measurement | All 32,000 rows | Reuse 15,072 rows | Ratio |
|---|---:|---:|---:|
| Decode, 15 samples per mode | 318.06 tok/s | 382.47 tok/s | 1.203× |
| With prefix evaluation | 289.38 tok/s | 341.37 tok/s | 1.180× |
| Mean first token | 22.86 ms | 22.52 ms | — |

Each arm generated 960 timed tokens over three story fragments, five alternating pairs each. All 15 paired ratios exceeded one. A separate three-pair repeat at a fresh launch measured 318.71 and 384.82 tok/s, or 1.207×. These are development prompts from one tiny model. Hardware power and thermal conditions were uncontrolled. Aggregate rates divide total output by total time. The proposal to reach 10× remains open.

The five-pair run is preserved here. The warmup compared 6,144,000 vocabulary scores bit for bit, then each timed run checked its IDs and stop condition. All three sequences hit 64 tokens. The IDs appear once per prompt. Setup of both heads took 25.09 ms and was excluded from the measured decode and prefix times. Both paths were resident during the experiment. No memory saving is claimed.

An earlier exploratory kernel that decoded each weight scale in the inner loop gave 1.825× in one trial. Moving common work out of both paths brought that down to 1.203×. The faster shared kernel and its smaller ratio are the basis for this report. Foreground throughput of Ollama, stock llama.cpp and the frustum proposer remain unmeasured. The field generator played no role in this improvement.
