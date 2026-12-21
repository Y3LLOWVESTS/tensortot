#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mode="${1:-micro}"
case "$mode" in cpu|metal|wgpu|micro|devices|check) ;; *) echo 'Use cpu, metal, wgpu, micro, devices or check' >&2; exit 2;; esac
shasum -a 256 -qc gpu/source.sha256
mkdir -p build/gpu01 runs/gpu01
export CARGO_TARGET_DIR="$PWD/build/gpu01/target"
if [[ "$mode" == check ]]; then
    cargo test --quiet --manifest-path gpu/Cargo.toml --locked --release -- --include-ignored --nocapture
    exit
fi
if [[ "$mode" != cpu ]]; then
    echo "Building GPU01 with locked dependencies (first build may take several minutes)"
    cargo build --quiet --release --locked --manifest-path gpu/Cargo.toml
    bin="$CARGO_TARGET_DIR/release/gpu01"
    if [[ "$mode" == devices ]]; then
        "$bin" devices
        exit
    fi
fi
for m in native/tt40/{source,inputs}.sha256; do shasum -a 256 -qc "$m"; done
out="$(mktemp -d runs/gpu01/micro.XXXXXX)"
echo "GPU01 | $out"
root="$(git config --local --get tensortot.sourceRoot || true)"
model="${TINY_GGUF:-}"
if [[ -z "$model" ]]; then
    for folder in "$PWD/models" "$root/models" "$HOME/Desktop/tensortot/models" "$HOME/Downloads"; do
        if [[ -f "$folder/stories15M-q4_0.gguf" ]]; then model="$folder/stories15M-q4_0.gguf"; break; fi
    done
fi
digest=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$digest" ]] || { echo 'Set TINY_GGUF to the pinned TinyStories checkpoint.' >&2; exit 1; }
bash gpu/build_cpu.sh
build/gpu01/cpu "$model" "$out/fixture.bin"
(
cd "$out"
shasum -a 256 fixture.bin > fixture.sha256
)
if [[ "$mode" == cpu ]]; then
    cat "$out/cpu.txt"
    exit
fi
arms=("$mode")
if [[ "$mode" == micro ]]; then arms=(metal wgpu); fi
rc=0
for arm in "${arms[@]}"; do
    echo "Backend $arm"
    if ! "$bin" "$arm" "$out/fixture.bin" "$out/$arm.tsv" 2>&1 | tee "$out/$arm.txt"; then rc=1; fi
done
echo "$out"
exit "$rc"
