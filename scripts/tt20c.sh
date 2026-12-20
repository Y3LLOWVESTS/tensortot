#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
[[ $# -eq 0 ]] || exit 2
src="$(cat runs/tt20b/latest)"
[[ "$src" =~ ^runs/tt20b/launch\.[a-zA-Z0-9]+$ && ! -L "$src" ]] || exit 1
(cd "$src" && shasum -a 256 -qc "$OLDPWD/evidence/tt20b/ids.sha256")
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo 'Use an Intel Mac for the TT20C execution adapter.' >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* ]] || { echo 'AVX2 is required.' >&2; exit 1; }
echo "$cfg" | grep -q "target_feature=\"fma\"" || { echo "FMA required"; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo 'Set TINY_GGUF to the pinned stories15M-q4_0.gguf.' >&2; exit 1; }
shasum -a 256 -q -c native/tt20c/base.sha256
for d in build runs build/tt20c runs/tt20c; do
    [[ ! -L "$d" ]] || exit 1
    mkdir -p "$d"
done
scratch="$(mktemp -d build/tt20c/work.XXXXXX)"
trap 'rm -rf "$scratch"' EXIT
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    sw_vers -productVersion
    uname -m
    echo "rustc ${flags[*]}"
    echo "tiny=$td"
    shasum -a 256 native/tt20c/base.sha256 native/tt20c/*.rs evidence/tt20b/ids.sha256 scripts/tt20c.sh
} > "$scratch/build.txt"
key="$(shasum -a 256 < "$scratch/build.txt" | cut -d ' ' -f1)"
program=main

bin="build/tt20c/$program-$key"
[[ ! -L "$bin" ]] || exit 1
if [[ ! -x "$bin" ]]; then
    rustc "${flags[@]}" "native/tt20c/$program.rs" -o "$scratch/lab"
    mv "$scratch/lab" "$bin"
fi
out="$(mktemp -d runs/tt20c/launch.XXXXXX)"
cp "$scratch/build.txt" "$out/build.txt"
"$bin" "$model" "$out" "$src" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 ./*) > "$scratch/results"
mv "$scratch/results" "$out/results.sha256"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt20c/latest
