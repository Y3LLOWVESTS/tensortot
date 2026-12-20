# TT18 · Orbit with a causal copy option

Run `bash scripts/tt18.sh full` in the repository root with the pinned TT17 checkpoint on Intel macOS. Check the saved benchmark with `bash scripts/tt18-verify.sh` or use `bash scripts/tt18-verify.sh latest` after a full run. See the TT17 README for the environment and 114-start protocol. The 16 holdout prompts are reused for comparison.

Echo keeps the frozen 512-row Orbit table. It scans the prompt and its own previous IDs for a match to the current suffix of at least two tokens. The longest match wins, with recent occurrences preferred. Match length is capped at the distance plus one. Copy the following token only if it is neither BOS nor EOS and the score gap is at most 0.28 times the match length minus one, with the multiplier capped at four. This rule is empirical. Copying can supply an ID outside the table. It can also reinforce a loop. The replay column counts changed decisions. All searching and updates are timed.

The separate audit uses Dense histories for 768 warm and 1536 holdout choices. It measures fixes, regressions and whether each missing token ever appeared earlier in the request. The latter gives an optimistic ceiling for a copy-only escape. No reference continuation enters timed generation. A speed ratio alone cannot pass the agreement test.

## Results

Across the 2,304 fixed-history decisions, Orbit got 854 right and Echo got 958 right. Echo saved 139 and lost 35. Only 62 of the 185 out-of-bank winners occurred earlier in the request. Echo recovered 23. The other 123 absent tokens need another source. Echo generated 420,700 candidates/s warm and matched zero of 114 replies. The model and timing controls are in evidence/tt18.
