#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $# -eq 0 || ( $# -eq 1 && "$1" == screen ) ]] || { echo "Usage: bash scripts/gfa06.sh [screen]" >&2; exit 2; }
[[ "$(uname -m)" == "x86_64" ]] || { echo "GFA06 requires x86_64 AVX2 and F16C" >&2; exit 1; }
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model="${GFA_MODEL:-$PWD/models/$name}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/$name"; fi
if [[ ! -f "$model" ]]; then
  echo "Missing GGUF. Set GFA_MODEL to the checkpoint path. See docs/GFA06.md" >&2
  exit 1
fi
for src in native/gfa03/codec.rs native/glimmer02/main.rs native/glimmer04/main.rs; do
  [[ -f "$src" ]] || { echo "Missing $src. Install the earlier TensorTot sources first." >&2; exit 1; }
done
mkdir -p build/gfa06 runs/gfa06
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
compile_gfa native/gfa06/main.rs build/gfa06/screen native/gfa06/*.rs native/gfa03/*.rs native/glimmer04/main.rs
compile_gfa native/glimmer02/main.rs build/gfa06/inventory
run="$(mktemp -d runs/gfa06/screen.XXXXXX)"
trap 'rm -f "$run/tensors.tsv" "$run/metadata.tsv" "$run/layers.tsv"' EXIT
build/gfa06/inventory "$model" "$run" inventory > /dev/null
build/gfa06/screen "$model" "$run" | tee "$run/report.txt"
rustc --version >> "$run/manifest.txt"
shasum -a 256 native/gfa06/*.rs native/gfa03/*.rs native/glimmer04/main.rs native/glimmer02/main.rs scripts/gfa06.sh >> "$run/manifest.txt"
echo "$run"
