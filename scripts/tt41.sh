#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
fail() {
    printf 'TT41 stopped. %s\n' "$1" >&2
    exit 1
}
mode="${1:-micro}"
[[ $# -le 1 && ( "$mode" == micro || "$mode" == check ) ]] || fail "Use bash scripts/tt41.sh micro or check."
[[ "$(uname -sm)" == 'Darwin x86_64' ]] || fail "Use the Intel Mac with AVX2 and FMA."
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* && "$cfg" == *'target_feature="fma"'* ]] || fail "AVX2 and FMA are required."
shasum -a 256 -qc native/tt41/source.sha256
shasum -a 256 -qc native/tt41/inputs.sha256
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
mkdir -p build/tt41
if [[ "$mode" == check ]]; then
    scratch="$(mktemp -d build/tt41/check.XXXXXX)"
    trap 'rm -rf "$scratch"' EXIT
    rustc "${flags[@]}" --test native/tt41/main.rs -o "$scratch/check"
    "$scratch/check" --quiet --exact model::synthetic41
    exit 0
fi
source_root="$(git config --local --get tensortot.sourceRoot || true)"
source_root="${source_root:-$HOME/Desktop/tensortot}"
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
model="${TINY_GGUF:-}"
if [[ -z "$model" ]]; then
    for dir in "$PWD/models" "$source_root/models" "$HOME/Downloads"; do
        if [[ -f "$dir/stories15M-q4_0.gguf" ]]; then
            model="$dir/stories15M-q4_0.gguf"
            break
        fi
    done
fi
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || fail "Set TINY_GGUF to the pinned stories15M-q4_0.gguf."
root="$PWD"
if [[ ! -f runs/tt21/teacher ]]; then
    if [[ -f "$source_root/runs/tt21/teacher" ]]; then
        root="$source_root"
    else
        TINY_GGUF="$model" bash scripts/tt21-prepare.sh
    fi
fi
pointer="$root/runs/tt21/teacher"
[[ -f "$pointer" && ! -L "$pointer" ]] || fail "Check $pointer."
relative="$(cat "$pointer")"
[[ "$relative" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ ]] || fail "Unexpected TT21 cache path in $pointer."
cache="$root/$relative"
[[ -d "$cache" && ! -L "$cache" ]] || fail "Expected a TT21 cache directory at $cache."
manifest="$PWD/native/tt21/data.sha256"
(
    cd "$cache"
    shasum -a 256 -qc "$manifest"
)
mkdir -p runs/tt41
out="$(mktemp -d runs/tt41/micro.XXXXXX)"
printf 'TT41 micro | %s\n' "$out"
{
    rustc -Vv
    printf 'rustc %s\n' "${flags[*]}"
    printf '%s\n' "$cfg"
    sysctl -n machdep.cpu.brand_string || uname -m
    printf 'model=%s\n' "$td"
    shasum -a 256 native/tt41/{source,inputs}.sha256 native/tt21/data.sha256
} > "$out/build.txt"
key="$(shasum -a 256 < "$out/build.txt" | cut -d ' ' -f1)"
bin="build/tt41/lab-$key"
if [[ ! -x "$bin" || ! -f "$bin.sha256" ]] || ! shasum -a 256 -qc "$bin.sha256"; then
    echo "Compiling TT41"
    rustc "${flags[@]}" native/tt41/main.rs -o "$out/lab"
    mv "$out/lab" "$bin"
    shasum -a 256 "$bin" > "$out/lab.sha256"
    mv "$out/lab.sha256" "$bin.sha256"
fi
cat "$bin.sha256" >> "$out/build.txt"
"$bin" "$model" "$out" "$cache" | tee "$out/summary.txt"
(
    cd "$out"
    shasum -a 256 audit.tsv calibration.tsv groups.tsv references.tsv replies.tsv verdict.tsv build.txt summary.txt schedule.txt retreat.tsv > results.sha256
    shasum -a 256 -qc results.sha256
)
printf '%s\n' "$out" > "$out/latest.tmp"
mv "$out/latest.tmp" runs/tt41/latest-micro
printf '%s\n' "$out"
