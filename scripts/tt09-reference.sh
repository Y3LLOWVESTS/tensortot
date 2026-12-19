set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LC_ALL=C
for d in runs runs/tt09; do
  [[ ! -L "$d" ]] || exit 1
  mkdir -p "$d"
done
tiny="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
smol="${SMOL_GGUF:-models/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
if [[ ! -f "$tiny" && -z "${TINY_GGUF:-}" ]]; then tiny="$HOME/Downloads/stories15M-q4_0.gguf"; fi
if [[ ! -f "$smol" && -z "${SMOL_GGUF:-}" ]]; then smol="$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf"; fi
if [[ ! -f "$smol" && -z "${SMOL_GGUF:-}" ]]; then echo 'Skipping missing SmolLM2'; smol=""; fi
src="$(mktemp -d runs/tt09/reference.XXXXXX)"
echo "TT09 | frozen Rust comparison | $src"
[[ "$(shasum -a 256 < evidence/tt09/fixtures.jsonl | cut -d ' ' -f1)" == f902e18608b12f78f38e861a3e63aedf21e0c7766d53574ac37aa2cb92fe243d ]] || exit 1
cp evidence/tt09/fixtures.jsonl "$src/cases.jsonl"
(cd "$src" && shasum -a 256 cases.jsonl > inputs.sha256)
bash scripts/tt09-stock.sh "$src" "$tiny" "$smol"
