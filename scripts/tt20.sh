#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-full}"
case "$mode" in
    review) cat evidence/tt20/summary.txt; exit 0 ;;
    check|full|screen|probe|micro) ;;
    *) echo 'Use probe, micro, screen, full, check or review.' >&2; exit 2 ;;
esac
[[ $# -le 2 ]] || exit 2
if [[ $# -eq 2 ]]; then
    [[ "$2" == /* && -f "$2" ]] || { echo 'Supply the absolute path of a TSV of caps and input IDs.' >&2; exit 2; }
fi
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo 'Use an Intel Mac for the TT20 execution adapter.' >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* ]] || { echo 'AVX2 is required.' >&2; exit 1; }
echo "$cfg" | grep -q "target_feature=\"fma\"" || { echo "FMA required"; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo 'Set TINY_GGUF to the pinned stories15M-q4_0.gguf.' >&2; exit 1; }
shasum -a 256 -q -c native/tt20/base.sha256
for d in build runs build/tt20 runs/tt20; do
    [[ ! -L "$d" ]] || exit 1
    mkdir -p "$d"
done
scratch="$(mktemp -d build/tt20/work.XXXXXX)"
trap 'rm -rf "$scratch"' EXIT
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    sw_vers -productVersion
    uname -m
    echo "rustc ${flags[*]}"
    echo "tiny=$td"
    shasum -a 256 native/tt20/base.sha256 native/tt20/*.rs native/tt20/*/*.rs scripts/tt20.sh
} > "$scratch/build.txt"
key="$(shasum -a 256 < "$scratch/build.txt" | cut -d ' ' -f1)"
program=main
if [[ "$mode" == probe ]]; then program=probe; fi
bin="build/tt20/$program-$key"
[[ ! -L "$bin" ]] || exit 1
if [[ ! -x "$bin" ]]; then
    rustc "${flags[@]}" "native/tt20/$program.rs" -o "$scratch/lab"
    mv "$scratch/lab" "$bin"
fi
if [[ "$mode" == check ]]; then echo 'TT20 build and model checks passed'; exit 0; fi
out="$(mktemp -d runs/tt20/launch.XXXXXX)"
reps=1
if [[ "$mode" == full ]]; then reps=2; fi
{
    cat "$scratch/build.txt"
    echo "threads=4 mode=$mode warm_repeats=$reps"
    shasum -a 256 "$bin"
    if [[ $# -eq 2 ]]; then echo "custom=$(shasum -a 256 < "$2" | cut -d ' ' -f1)"; fi
} > "$out/build.txt"
echo "TT20 | $out | $mode"
if [[ $# -eq 2 ]]; then
    "$bin" "$model" "$out" "$reps" "$mode" "$2" | tee "$out/summary.txt"
else
    "$bin" "$model" "$out" "$reps" "$mode" | tee "$out/summary.txt"
fi
(cd "$out" && shasum -a 256 ./*) > "$scratch/results"
mv "$scratch/results" "$out/results.sha256"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt20/latest



