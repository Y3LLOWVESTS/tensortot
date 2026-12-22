#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == 'Darwin x86_64' ]] || { echo 'GPU04 requires Intel macOS'; exit 1; }
shasum -a 256 -qc gpu04/source.sha256
shasum -a 256 -qc gpu04/inputs.sha256
model="${TINY_GGUF:-}"
if [[ -z "$model" ]]; then
    for candidate in "$PWD/models/stories15M-q4_0.gguf" "$HOME/Downloads/stories15M-q4_0.gguf"; do
        if [[ -f "$candidate" ]]; then model="$candidate"; break; fi
    done
fi
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 ]] || { echo 'Set TINY_GGUF to the frozen TinyStories GGUF'; exit 1; }
mkdir -p runs/gpu04 build/gpu04
out="$(mktemp -d runs/gpu04/screen.XXXXXX)"
export CARGO_TARGET_DIR="$PWD/build/gpu04/target"
export RUSTFLAGS="-C target-cpu=native"
unset CARGO_ENCODED_RUSTFLAGS
cargo build --quiet --locked --release --manifest-path gpu04/Cargo.toml
bin="$CARGO_TARGET_DIR/release/gpu04"
"$bin" "$model" "$out" | tee "$out/summary.txt"
shasum -a 256 "$bin" gpu04/source.sha256 gpu04/inputs.sha256 > "$out/build.sha256"
(cd "$out" && shasum -a 256 operators.tsv summary.txt build.sha256 > results.sha256)
printf '%s\n' "$out"
