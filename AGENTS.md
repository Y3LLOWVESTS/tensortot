# tensortot

Build a Rust research prototype for faster batch-one generation. Keep this folder independent of K8DNZ. Treat source models and the K8DNZ tree as read-only. Work in this project when developing tensortot. Any future changes to K8DNZ itself belong on vision/fixed-frustum-v1 with separate authorization.

Keep the geometry and mathematical observer deterministic. Use integer turns, checked clocks and explicit fixed-point arithmetic. Keep floating-point model arithmetic inside an external engine or an explicitly isolated comparison adapter. Use Bash for scripts, with comment-free pasteable blocks. Never use Python. Supply full files and paths for handoffs.

Prefer one targeted check and one short result line per question. Avoid large traces, broad test sweeps and repeated regression runs. Keep fixtures, model digests and benchmark configuration reproducible. Do not put weights, generated binaries or prompt histories in Git.

Read tensortot_Build_Plan.md and evidence/pilot.txt first. The next milestone is the stock llama.cpp baseline and a verification-cost screen. Preserve the original model and the sampler. Report synthetic operator, real operator, engine and token measurements separately. A 10× claim requires measured committed tokens per second and the declared quality checks.
