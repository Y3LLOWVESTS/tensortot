# tensortot TT03

Open **tensortot_Build_Plan_v2.md** for the research decisions, experimental methods, evidence and next experiments. The kit is independent of the repositories. Run commands inside the extracted TT03 directory. The recorded data is already included.

| Command | Purpose |
|---|---|
| `bash review.sh` | Recompute the saved summary without running a model. Needs jq and standard macOS tools. |
| `bash run.sh decode` | Rebuild and time TT02, the fused body, then TT03 in rotated order. Checks original IDs and logits. |
| `bash run.sh field` | Calibrate and evaluate fixed, mapped and control projections. Includes the integer access benchmark. |
| `bash run.sh verify` | Check serial vs ideal proposal costs. The deliberately free proposals are diagnostic only. |
| `bash stock.sh` | Run a separate greedy 64-token Ollama API screen with the installed stock tag. |
| `bash control.sh smol` | Optional standalone native comparison using a private Unix socket. This arm was blocked at socket bind during development. |

For a fresh Rust run, use an Intel Mac with AVX2 and Rust 1.96.1 or a compatible compiler. Run from the TT03 folder. Default input is `$HOME/Downloads/stories15M-q4_0.gguf`. Set TINY_GGUF to another location for those identical bytes. Verify the input digest before any adaptation. The optional native arm uses `$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf` or SMOL_GGUF. It checks a separate digest. No model files are included.

The folder printed at the beginning of each live run is temporary. The bundled results do not change. The archived baseline driver is for source comparison only. The build uses src/main.rs. TT03 exact decoding and the approximate field diagnostics are separate. Agreement with Ollama on every prompt has not been established. No 10× claim is made.
