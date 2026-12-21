#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-stress}"
case "$mode" in micro|stress|full) ;; *) exit 2 ;; esac
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo "Use the pinned Intel Mac adapter" >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* && "$cfg" == *'target_feature="fma"'* ]] || { echo "AVX2 and FMA required" >&2; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo "Set TINY_GGUF to the pinned checkpoint." >&2; exit 1; }
shasum -a 256 -qc native/tt21/base.sha256
for d in tt22 tt23 tt24 tt25 tt32; do shasum -a 256 -qc "native/$d/source.sha256"; done
if [[ ! -f runs/tt21/teacher ]]; then TINY_GGUF="$model" bash scripts/tt21-prepare.sh; fi
cache="$(cat runs/tt21/teacher)"
[[ "$cache" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ && ! -L "$cache" ]] || exit 1
(cd "$cache" && shasum -a 256 -qc "$OLDPWD/native/tt21/data.sha256")
mkdir -p runs/tt32 build/tt32
out="$(mktemp -d "runs/tt32/$mode.XXXXXX")"
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    echo "rustc ${flags[*]}"
    echo "model=$td"
    shasum -a 256 native/tt21/*.sha256 native/tt{22,23,24,25,31}/source.sha256
} > "$out/build.txt"
bin="build/tt32/lab-$(shasum -a 256 < "$out/build.txt" | cut -d ' ' -f1)"
if [[ ! -x "$bin" ]]; then
    rustc "${flags[@]}" native/tt32/main.rs -o "$out/lab"
    mv "$out/lab" "$bin"
fi
"$bin" "$model" "$out" "$cache" "$mode" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 *.tsv *.txt > results.sha256)
echo "$out" > "runs/tt32/latest-$mode"
echo "$out"
