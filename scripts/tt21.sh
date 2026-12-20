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
mode="${1:-probe}"
case "$mode" in
    probe|dev|pairs|test|small|confirm|transfer) ;;
    *) exit 2 ;;
esac
if [[ ! -f runs/tt21/teacher ]]; then bash scripts/tt21-prepare.sh; fi
cache="$(cat runs/tt21/teacher)"
[[ "$cache" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ && ! -L "$cache" ]] || exit 1
(cd "$cache" && shasum -a 256 -qc "$OLDPWD/native/tt21/data.sha256")
out="$(mktemp -d runs/tt21/"$mode".XXXXXX)"
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes --cfg tt21)
{
    rustc -Vv
    echo "rustc ${flags[*]}"
    echo "mode=$mode model=$td"
    shasum -a 256 native/tt21/*.sha256 native/tt21/*.rs scripts/tt21.sh scripts/tt21-prepare.sh
} > "$out/build.txt"
bin="build/tt21/lab-$(tail -n +1 "$out/build.txt" | sed '/^mode=/d' | shasum -a 256 | cut -d ' ' -f1)"
if [[ ! -x "$bin" ]]; then
    rustc "${flags[@]}" native/tt21/prepare.rs -o "$out/lab"
    mv "$out/lab" "$bin"
fi
"$bin" "$model" "$out" "$cache" "$mode" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 */*.tsv build.txt */output.ids summary.txt > results.sha256)
printf '%s\n' "$out" > "$out/link"
mv "$out/link" "runs/tt21/$mode"
bash scripts/tt21-report.sh "$mode"
