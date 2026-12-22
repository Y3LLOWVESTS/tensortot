#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
fail() {
    printf 'GPU08 stopped. %s\n' "$1" >&2
    exit 1
}
mode="${1:-micro}"
[[ $# -le 1 && ( "$mode" == micro || "$mode" == audit ) ]] || fail "Use bash scripts/gpu08.sh micro or bash scripts/gpu08.sh audit."
[[ "$(uname -sm)" == 'Darwin x86_64' ]] || fail "The reference adapter requires Intel macOS. The micro run requires Metal."
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* && "$cfg" == *'target_feature="fma"'* ]] || fail "AVX2 and FMA are required."
for m in gpu08/source.sha256 gpu08/inputs.sha256 gpu02/source.sha256 native/tt40/source.sha256 native/tt40/inputs.sha256; do
    shasum -a 256 -qc "$m" || fail "Source check failed for $m."
done
source_root="$(git config --local --get tensortot.sourceRoot 2>/dev/null || true)"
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
        fail "Missing TT21 data. Prepare it once with bash scripts/tt21-prepare.sh."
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
mkdir -p runs/gpu08 build/gpu08
out="$(mktemp -d "runs/gpu08/$mode.XXXXXX")"
printf 'GPU08 %s | %s\n' "$mode" "$out"
export CARGO_TARGET_DIR="$PWD/build/gpu08/target"
export RUSTFLAGS="-C target-cpu=native"
unset CARGO_ENCODED_RUSTFLAGS
printf 'Building GPU08 with locked dependencies\n'
cargo build --quiet --locked --release --manifest-path gpu08/Cargo.toml
bin="$CARGO_TARGET_DIR/release/gpu08"
{
    rustc -Vv
    cargo -V
    printf 'mode=%s\nmodel=%s\nflags=%s\n' "$mode" "$td" "$RUSTFLAGS"
    sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
    shasum -a 256 gpu08/source.sha256 gpu08/inputs.sha256 "$bin"
} >"$out/build.txt"
"$bin" "$model" "$out" "$cache" "$mode" 2>&1 | tee "$out/summary.txt"
(
    cd "$out"
    shasum -a 256 build.txt summary.txt *.tsv > results.sha256
    shasum -a 256 -qc results.sha256
)
printf '%s\n' "$out"
