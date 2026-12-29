#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $# -eq 0 || ( $# -eq 1 && "$1" == screen ) ]] || { echo "Usage: bash scripts/gfa07.sh [screen]" >&2; exit 2; }
[[ "$(uname -m)" == "x86_64" ]] || { echo "GFA07 requires x86_64 AVX2 and F16C" >&2; exit 1; }
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model="${GFA_MODEL:-$PWD/models/$name}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/$name"; fi
if [[ ! -f "$model" ]]; then
  echo "Missing GGUF. Set GFA_MODEL to the checkpoint path. See docs/GFA07.md" >&2
  exit 1
fi
for src in native/gfa05/kernel.rs native/gfa03/codec.rs native/glimmer02/main.rs native/glimmer04/main.rs; do
  [[ -f "$src" ]] || { echo "Missing $src. Install the earlier TensorTot sources first." >&2; exit 1; }
done
mkdir -p build/gfa07 runs/gfa07
compile_gfa() {
  local source="$1" target="$2" dep
  shift 2
  for dep in "$source" "$@"; do
    if [[ ! -x "$target" || "$dep" -nt "$target" || "$0" -nt "$target" ]]; then
      rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes "$source" -o "$target"
      break
    fi
  done
}
compile_gfa native/gfa07/main.rs build/gfa07/screen native/gfa07/*.rs native/gfa03/*.rs native/gfa05/kernel.rs native/glimmer04/main.rs
compile_gfa native/glimmer02/main.rs build/gfa07/inventory
run="$(mktemp -d runs/gfa07/screen.XXXXXX)"
trap 'rm -f "$run/tensors.tsv" "$run/metadata.tsv" "$run/layers.tsv"' EXIT
build/gfa07/inventory "$model" "$run" inventory > /dev/null
build/gfa07/screen "$model" "$run" | tee "$run/report.txt"
rustc --version >> "$run/manifest.txt"
shasum -a 256 native/gfa07/*.rs native/gfa03/*.rs native/gfa05/kernel.rs native/glimmer04/main.rs native/glimmer02/main.rs scripts/gfa07.sh >> "$run/manifest.txt"
echo "$run"
