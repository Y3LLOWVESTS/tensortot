#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TINY_GGUF="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
bash scripts/tt15.sh check
dir=$(mktemp -d runs/tt15/structure.XXXXXX)
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt15/profile/probe15.rs -o "$dir/probe"
"$dir/probe" "$TINY_GGUF" "$dir"
(cd "$dir" && shasum -a 256 *.tsv > results.sha256)
echo "TT15 motion and sampled ranks | $dir"
