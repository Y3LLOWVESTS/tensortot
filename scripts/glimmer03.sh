#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
default_model="$PWD/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
if [[ ! -f "$default_model" ]]; then default_model="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
model="${GLIMMER_GGUF:-$default_model}"
case "${1:-micro}" in
micro) layers=8 ;;
full) layers=52 ;;
*) exit 1 ;;
esac
test -f "$model"
mkdir -p build/glimmer03 runs/glimmer03
run="$(mktemp -d runs/glimmer03/run.XXXXXX)"
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/glimmer03/main.rs -o build/glimmer03/glimmer03
vm_stat > "$run/before"
/usr/bin/time -l build/glimmer03/glimmer03 "$model" "$layers" 2>&1 | tee "$run/report.txt"
vm_stat > "$run/after"
awk '/^Pageins:|^Swapouts:/{if(NR==FNR)a[$1]=$2;else print "System",$1,$2-a[$1],"pages"}' "$run/before" "$run/after" | tee -a "$run/report.txt"
echo "$run"
