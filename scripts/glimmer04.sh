#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
default_model="$PWD/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
if [[ ! -f "$default_model" ]]; then default_model="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
model="${GLIMMER_GGUF:-$default_model}"
mode="${1:-micro}"
case "$mode" in micro|full) ;; *) echo "Use micro or full" >&2; exit 1 ;; esac
test -f "$model"
mkdir -p build/glimmer04 runs/glimmer04
run="$(mktemp -d runs/glimmer04/$mode.XXXXXX)"
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/glimmer02/main.rs -o build/glimmer04/inventory
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/glimmer04/main.rs -o build/glimmer04/glimmer04
build/glimmer04/inventory "$model" "$run" inventory > "$run/inventory.txt"
vm_stat > "$run/before"
echo "GLIMMER04 | $run"
set +e
/usr/bin/time -p build/glimmer04/glimmer04 "$model" "$run/tensors.tsv" "$mode" > "$run/report.txt" 2>&1
status=$?
set -e
vm_stat > "$run/after"
awk '/^Pageins:|^Swapouts:/{if(NR==FNR)a[$1]=$2;else print "System",$1,$2-a[$1],"pages"}' "$run/before" "$run/after" >> "$run/report.txt"
awk '/^GLIMMER04|^AVX2|^blk\.|^Total|^Same tandem|^Packed|^Verification|^5x|maximum resident set size|^System|panicked|^error|^note/' "$run/report.txt"
echo "$run"
exit "$status"
