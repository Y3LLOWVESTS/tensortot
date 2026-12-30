#!/bin/bash
set -euo pipefail
export LC_ALL=C
dir=${1:?run folder}
nv=${2:?vocabulary size}
here=$(cd "$(dirname "$0")" && pwd)
cd "$dir"
[[ "$(head -1 stock.txt)" == "$(head -1 trial.txt)" ]] || { echo "Prompt mismatch" >&2; exit 1; }
awk '/^stock step=/{split($3,a,"=");print a[2]}' stock.txt > stock.ids
awk '/^w24 round=/{sub(/.* ids=/,"");gsub(/,/,"\n");print}' trial.txt > trial.ids
n=$(awk 'END{print NR}' stock.ids)
[[ $n -gt 0 && $n -le 24 ]] || { echo "Invalid length" >&2; exit 1; }
cmp -s stock.ids trial.ids || { echo "Token ID mismatch. No qualified ratio." >&2; exit 1; }
[[ "$(stat -f %z ref.f32)" == "$((4*nv*n))" ]] || { echo "Incomplete reference" >&2; exit 1; }
cmp -s ref.f32 trial.f32 || { echo "Logit bits differ. No qualified ratio." >&2; exit 1; }
shasum -a 256 ref.f32 trial.f32 > scores.sha256
bash "$here/gfa13-report.sh" . "$nv"
