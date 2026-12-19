set -euo pipefail
cd "$(dirname "$0")/.."
tmp="$(mktemp -d "${TMPDIR:-/tmp}/tt05-release.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
git ls-files > "$tmp/paths"
if grep -Ei '(^|/)(models|runs|build|vendor|target|codebundles|secrets|\.env[^/]*)(/|$)|\.(gguf|safetensors|log|dylib|bin|pem|key|pt|onnx|ckpt)$|^tensortot TT04 installer' "$tmp/paths"; then
 echo "Review the listed index entries before publication." >&2
 exit 1
fi
if git ls-files --stage | grep '^120000 ' > "$tmp/links"; then echo "Review symlinks in the index first." >&2; exit 1; fi
git checkout-index --all --prefix="$tmp/tree/"
test -f "$tmp/tree/docs/TT05-files.txt" || { echo "Stage the TT05 project files first." >&2; exit 1; }
while IFS= read -r f; do
 [[ -f "$tmp/tree/$f" ]] || { echo "Missing from Git index: $f" >&2; exit 1; }
done < "$tmp/tree/docs/TT05-files.txt"
if [[ -z "${TINY_GGUF:-}" && -f models/stories15M-q4_0.gguf ]]; then export TINY_GGUF="$PWD/models/stories15M-q4_0.gguf"; fi
if [[ -n "${TINY_GGUF:-}" && "$TINY_GGUF" != /* ]]; then export TINY_GGUF="$PWD/$TINY_GGUF"; fi
bash "$tmp/tree/scripts/tt05.sh" check
echo 'TT05 index export PASS'
