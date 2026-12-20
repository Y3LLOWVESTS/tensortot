#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo 'Use an Intel Mac for the TT21 execution adapter.' >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* ]] || { echo 'AVX2 is required.' >&2; exit 1; }
echo "$cfg" | grep -q "target_feature=\"fma\"" || { echo "FMA required"; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo 'Set TINY_GGUF to the pinned stories15M-q4_0.gguf.' >&2; exit 1; }
shasum -a 256 -qc native/tt21/base.sha256
mkdir -p build/tt21 runs/tt21
out="$(mktemp -d runs/tt21/teacher.XXXXXX)"
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
rustc "${flags[@]}" native/tt21/prepare.rs -o "$out/prepare"
"$out/prepare" "$model" "$out" | tee "$out/summary.txt"
rm "$out/prepare"
(cd "$out" && shasum -a 256 teacher.tsv prompts.tsv > data.sha256)
printf '%s\n' "$out" > "$out/link"
mv "$out/link" runs/tt21/teacher
