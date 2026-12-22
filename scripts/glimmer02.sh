#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mode="${1:-scan}"
case "$mode" in inventory|scan) ;; *) echo "Use inventory or scan" >&2; exit 1;; esac
default_model="$PWD/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
if [[ ! -f "$default_model" ]]; then default_model="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
model="${GLIMMER_GGUF:-$default_model}"
test -f "$model"
mkdir -p build/glimmer02 runs/glimmer02
run="$(mktemp -d runs/glimmer02/$mode.XXXXXX)"
echo "GLIMMER02 | $run"
rustc --edition=2021 -C opt-level=3 -C overflow-checks=yes native/glimmer02/main.rs -o build/glimmer02/glimmer02
vm_stat > "$run/before"
build/glimmer02/glimmer02 "$model" "$run" "$mode" | tee "$run/report.txt"
vm_stat > "$run/after"
awk '/^Pageins:|^Swapouts:/{if(NR==FNR)a[$1]=$2;else print "System",$1,$2-a[$1],"pages"}' "$run/before" "$run/after" | tee -a "$run/report.txt"
df -h . | tail -1
