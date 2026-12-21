#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-micro}"
case "$mode" in micro|full) ;; *) echo "Use bash scripts/tt34.sh micro or full" >&2; exit 2;; esac
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo "Use the Intel Mac with AVX2 and FMA." >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* && "$cfg" == *'target_feature="fma"'* ]] || { echo "AVX2 and FMA required" >&2; exit 1; }
shasum -a 256 -qc native/tt34/source.sha256
shasum -a 256 -qc native/tt34/inputs.sha256
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo "Set TINY_GGUF to the pinned TinyStories 15M Q4_0 checkpoint." >&2; exit 1; }
if [[ ! -f runs/tt21/teacher ]]; then TINY_GGUF="$model" bash scripts/tt21-prepare.sh; fi
cache="$(cat runs/tt21/teacher)"
[[ "$cache" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ && ! -L "$cache" ]] || { echo "Check runs/tt21/teacher" >&2; exit 1; }
manifest="$PWD/native/tt21/data.sha256"
(cd "$cache" && shasum -a 256 -qc "$manifest")
mkdir -p runs/tt34 build/tt34
out="$(mktemp -d "runs/tt34/$mode.XXXXXX")"
printf 'TT34 %s | %s\n' "$mode" "$out"
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    echo "rustc ${flags[*]}"
    echo "$cfg"
    echo "model=$td"
    shasum -a 256 native/tt34/{source,inputs}.sha256
} > "$out/build.txt"
bin="build/tt34/lab-$(shasum -a 256 < "$out/build.txt" | cut -d ' ' -f1)"
if [[ ! -x "$bin" ]]; then
    echo "Compiling TT34"
    rustc "${flags[@]}" native/tt34/main.rs -o "$out/lab"
    mv "$out/lab" "$bin"
fi
"$bin" "$model" "$out" "$cache" "$mode" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 references.tsv replies.tsv audit.tsv layouts.tsv groups.tsv temporal.tsv build.txt summary.txt > results.sha256 && shasum -a 256 -qc results.sha256)
printf '%s\n' "$out" > "$out/latest.tmp"
mv "$out/latest.tmp" "runs/tt34/latest-$mode"
echo "$out"
