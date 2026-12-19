#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo 'Use an Intel Mac for the TT12 execution adapter.' >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* ]] || { echo 'AVX2 is required.' >&2; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo 'Set TINY_GGUF to the pinned stories15M-q4_0.gguf.' >&2; exit 1; }
shasum -a 256 -q -c native/tt12/base.sha256
for d in build runs build/tt12 runs/tt12; do
    [[ ! -L "$d" ]] || exit 1
    mkdir -p "$d"
done
scratch="$(mktemp -d build/tt12/work.XXXXXX)"
trap 'rm -rf "$scratch"' EXIT
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    sw_vers -productVersion
    uname -m
    echo "rustc ${flags[*]}"
    echo "tiny=$td"
    shasum -a 256 native/tt12/base.sha256 native/tt12/body/dual.rs native/tt12/head/bands.rs native/tt12/repair/*.rs native/tt12/repair/starts.tsv scripts/tt12-repair.sh
} > "$scratch/build.txt"
key="$(shasum -a 256 < "$scratch/build.txt" | cut -d ' ' -f1)"
bin="build/tt12/repair-$key"
[[ ! -L "$bin" ]] || exit 1
if [[ ! -x "$bin" ]]; then
    rustc "${flags[@]}" native/tt12/repair/main.rs -o "$scratch/lab"
    mv "$scratch/lab" "$bin"
fi
if [[ "${1:-}" == check ]]; then echo 'TT12 repair build passed'; exit 0; fi
out="$(mktemp -d runs/tt12/repair.XXXXXX)"
cp "$scratch/build.txt" "$out/repair-build.txt"
shasum -a 256 "$bin" >> "$out/repair-build.txt"
"$bin" "$model" "$out" | tee "$out/repair-summary.txt"
(cd "$out" && shasum -a 256 ./*) > "$scratch/results"
mv "$scratch/results" "$out/results.sha256"
printf '%s\n' "$out" > "$scratch/latest"
mv "$scratch/latest" runs/tt12/latest-repair
