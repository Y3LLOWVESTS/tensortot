#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mode="${1:-check}"
case "$mode" in check|screen|verify) ;; *) echo "Use check, screen or verify" >&2; exit 2 ;; esac
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model="${GFA_MODEL:-$PWD/models/$name}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/$name"; fi
if [[ "$mode" != check && ! -f "$model" ]]; then
  echo "Missing GGUF. Set GFA_MODEL to the checkpoint path. See docs/GFA01.md" >&2
  exit 1
fi
if [[ "$mode" == verify ]]; then
  digest="$(shasum -a 256 < "$model" | awk '{print $1}')"
  [[ "$digest" == ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91 ]] || { echo "Checkpoint SHA-256 mismatch" >&2; exit 1; }
  echo "GFA01 checkpoint SHA-256 PASS"
  exit 0
fi
mkdir -p build/gfa01
compile_gfa() {
  local source="$1" target="$2" dep
  shift 2
  for dep in "$source" "$@"; do
    if [[ ! -x "$target" || "$dep" -nt "$target" || "$0" -nt "$target" ]]; then
      rustc --edition=2021 -C opt-level=3 -C overflow-checks=yes "$source" -o "$target"
      break
    fi
  done
}
compile_gfa native/gfa01/main.rs build/gfa01/screen native/gfa01/*.rs
if [[ "$mode" == check ]]; then exec build/gfa01/screen; fi
compile_gfa native/glimmer02/main.rs build/gfa01/inventory
mkdir -p runs/gfa01
run="$(mktemp -d runs/gfa01/screen.XXXXXX)"
build/gfa01/inventory "$model" "$run" inventory > /dev/null
build/gfa01/screen "$model" "$run" | tee "$run/report.txt"
rustc --version >> "$run/manifest.txt"
shasum -a 256 native/gfa01/*.rs native/glimmer02/main.rs scripts/gfa01.sh >> "$run/manifest.txt"
rm -f "$run/tensors.tsv" "$run/metadata.tsv" "$run/layers.tsv"
echo "$run"
